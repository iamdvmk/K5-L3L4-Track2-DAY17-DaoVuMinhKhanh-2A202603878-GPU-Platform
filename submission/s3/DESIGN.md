# LogiX-VN parcel classifier · scale ×100

> Phần máy đọc: [`design.yaml`](design.yaml) · manifest: [`manifests/classifier.yaml`](manifests/classifier.yaml), [`manifests/scaling.yaml`](manifests/scaling.yaml).
> Số liệu dẫn từ [`results/s1.json`](../../results/s1.json) và [`results/s2.json`](../../results/s2.json).

## 1. Ứng dụng và tải
- Ai dùng, một request đi qua những bước nào: người dùng là **băng chuyền tại các trạm phân loại** của LogiX-VN, không phải người. Camera trên băng chụp mỗi kiện → gửi ảnh lên `gateway-preprocess` (nhận HTTP, decode JPEG, kiểm tra ảnh hỏng, resize về 32×32 uint8 như S1) → đẩy vào hàng đợi Redis → `classifier` lấy theo batch động, chạy ResNet-18 fp16 trên GPU (tiền xử lý còn lại làm trên GPU như tag `gpu-preproc`) → `result-writer` ghi nhãn + confidence vào WMS/DB và trả hướng rẽ cho PLC băng chuyền. Hiện tại là 1 trạm chạy trên một máy; mục tiêu ×100 trạm.
- Giả định tải: peak **200 rps**, peak/trung bình **3×**, SLO p95 **200 ms**.
- Vì sao tôi tin vào giả định này: 100 trạm × ~2 kiện/s mỗi trạm ở giờ cao điểm = 200 ảnh/s (mỗi kiện một ảnh). Băng chuyền chạy liên tục nên tải phụ thuộc giờ làm và đổi ca chứ không có đuôi dài như web; trung bình cả ngày thấp hơn khoảng 3 lần vì ca đêm ít kiện. SLO 200 ms đến từ cơ học: kiện đi từ camera đến cửa rẽ mất cỡ vài trăm ms, nên nhãn phải về trước lúc đó, nếu không kiện bị đẩy sang làn xử lý tay. Đây là giả định — số thật phải lấy từ log quét mã của WMS (số kiện / trạm / giây theo giờ).
- Nếu giả định sai (ví dụ tải gấp 3), cái gì vỡ trước: ở 600 rps, `gateway-preprocess` cần ⌈600 / (80·0.7)⌉ = **11** replica, nhưng HPA hiện cho tối đa 8 → gateway vỡ trước: CPU bão hoà, camera bị timeout trước cả khi ảnh vào hàng đợi. `result-writer` cần ⌈600 / 280⌉ = 3 replica (cần thêm scaler cho tầng này, xem §6). GPU thì gần như không đổi: 600 / 24,102 ≈ 2.5 % — vẫn 1 replica. Kịch bản dự phòng: nâng `maxReplicas` gateway lên 12 và đo lại `per_replica_rps` thật của gateway, vì đó là con số giả định lớn nhất.

## 2. Nút thắt nằm ở đâu
| Tầng | Loại | Bằng chứng |
|---|---|---|
| gateway-preprocess | CPU-bound | S2: W1 (Python thuần) với processes S(4)=2.89, S(8)=3.04, Amdahl s ≈ 0.21 |
| classifier | GPU-bound | S1: X_gpu = 24,102 img/s ở batch 256, p95 8.96 ms, T_cold = 0.19 s |
| result-writer | IO-bound | S2: W3 với async 8.17× / threads 7.89× |

- Nút thắt thực sự của hệ thống ở 200 rps: **không phải GPU**. 200 / 24,102 ≈ 0.8 % công suất một T4. Kể cả khi trên thực tế batch nhỏ (200 rps với cửa sổ gom 50 ms → batch ~10 ảnh) và lấy số thận trọng hơn của S1 ở batch 16 (tag `no-item`, fp32: 4,240 img/s) thì vẫn chỉ ~5 %. Nút thắt là **tầng CPU Python ở gateway** (decode + resize từng ảnh) — cũng chính là nút thắt đầu tiên tìm thấy ở S1 (baseline: 62 % thời gian infer là tiền xử lý PIL trên CPU). Bài học S1 áp dụng lại: đẩy càng nhiều tiền xử lý xuống GPU càng tốt, gateway chỉ nên decode và gửi uint8.
- Điều đó nói gì về số process mỗi pod gateway: đường scaling W1 ở S2 bão hoà sau 4 process (2.89× → 3.04× khi gấp đôi lên 8; trần ~1/s ≈ 4.8×). Vậy mỗi pod gateway chạy **4 process trên 4 vCPU**; cần thêm công suất thì thêm pod (HPA), không nhồi thêm process. Vì phần "tuần tự" ở S2 chủ yếu là chi phí khởi động process, các process phải sống lâu (một pool cho cả vòng đời pod, không tạo theo request).

## 3. Sizing
| Tầng | λ·share | X (rps/replica) | ρ | replicas peak = ⌈λ/(Xρ)⌉ | W (s) | L = λW | T_cold (s) | headroom λ·T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gateway-preprocess | 200 | 80 (giả định) | 0.7 | 4 | 0.03 | 6 | 10 | 2,000 |
| classifier | 200 | 24,101.8 (S1) | 0.5 | 1 | 0.05 | 10 | 45 (giả định) | 9,000 |
| result-writer | 200 | 400 (giả định) | 0.7 | 1 | 0.06 | 12 | 5 | 1,000 |

Ngân sách latency theo W: 0.03 + 0.05 + 0.06 = 0.14 s < SLO 0.2 s, còn ~60 ms cho mạng camera → gateway và hàng đợi.

- Nguồn của từng con số giả định và cách tôi sẽ đo lại:
  - **gateway 80 rps/replica**: suy từ S2 — 4 process cho ~2.9× một process; nếu decode + resize một ảnh camera tốn ~35 ms CPU Python thì một process được ~28 ảnh/s, ×2.9 ≈ 80. Đo lại: chạy 1 pod với `limits.cpu: 4`, bắn tải bằng k6/locust với ảnh camera thật, tăng dần rps tới khi p95 của gateway vượt 30 ms — đó là X thật.
  - **result-writer 400 rps/replica**: theo Little, một replica async với c lời gọi đồng thời, mỗi lời gọi ~60 ms (như W3) cho X = c / 0.06; 400 rps cần c ≈ 24 kết nối đồng thời tới DB, nằm trong mức một connection pool bình thường. S2 cho thấy async giữ được gần trọn speed-up (8.17× với 8 kết nối). Đo lại với WMS/DB thật: độ trễ ghi thật và giới hạn kết nối của DB mới quyết định X.
  - **classifier 45 s cold start**: ước lượng = kéo image PyTorch+CUDA (vài GB) + khởi động container + `import torch` + tạo CUDA context + nạp weights + warm-up. Đo lại: thời gian từ event `Scheduled` đến khi pod `Ready` (`kubectl get events` / `kubectl get pod -w`), tách riêng lần có image cache và lần node mới phải kéo image.
  - **gateway 10 s, result-writer 5 s**: image CPU nhỏ, không có CUDA; đo theo cách tương tự.
- Vì sao T_cold của pod (45 s) khác T_cold đo ở S1 (0.19 s): 0.19 s ở S1 chỉ là `build_model` + `load_state_dict` từ checkpoint **đã ở trong RAM** + đưa lên GPU + batch đầu tiên, đo **trong cùng process vừa train xong** — `import torch`, CUDA context, cuDNN, dữ liệu đều đã nóng. Một pod mới phải làm mọi thứ từ đầu: scheduler xếp chỗ, kubelet kéo image vài GB (phần lâu nhất nếu node chưa có cache), khởi động container, import torch (vài giây), tạo CUDA context, tải weights từ object storage, rồi mới đến 0.19 s kia. Nếu không có node GPU rảnh và cluster autoscaler phải tạo node mới, còn cộng thêm vài phút cho VM + driver — khi đó 45 s còn là lạc quan.
- Headroom 9,000 request trong lúc pod classifier khởi động nghĩa là gì cho thiết kế: trong 45 s một pod mới khởi động, có 200 × 45 = 9,000 ảnh đến mà pod mới chưa giúp được gì. Với SLO 200 ms, **không thể dùng scale-up để cứu một đợt tải** ở tầng GPU — đến lúc pod mới Ready thì đợt đó đã qua hoặc toàn bộ 9,000 kiện đã trễ SLO. Hệ quả: (1) công suất phải có sẵn — may mắn là một T4 có dư ~100×, nên replica đang chạy tự gánh được mọi đợt tải hợp lý; (2) rủi ro thật sự không phải thiếu công suất mà là **pod duy nhất chết**: 45 s không có classifier = ~9,000 kiện bị đẩy sang làn tay. Nên hàng đợi phải đủ chứa 9,000 ảnh (9,000 × ~3 KB uint8 32×32 ≈ 27 MB, Redis chịu dễ dàng) để không mất ảnh, và có đường fallback (§7) hoặc replica dự phòng (§8, đánh đổi chi phí). (3) Không dùng serverless/scale-to-zero cho classifier.

## 4. Kiến trúc
```
  100 trạm phân loại
  ┌────────┐ ┌────────┐       ┌────────┐
  │camera 1│ │camera 2│  ...  │cam 100 │      ~2 ảnh/s mỗi trạm, peak 200 rps
  └───┬────┘ └───┬────┘       └───┬────┘
      └──────────┼────────────────┘  HTTP POST ảnh JPEG
                 ▼
  ┌──────────────────────────────────────┐
  │ gateway-preprocess  (Deployment)     │  CPU-bound · 4 process/pod · 2–8 pod
  │ decode JPEG → kiểm tra → uint8 32×32 │  scale: HPA theo CPU 70 %
  └──────────────────┬───────────────────┘
                     │ LPUSH
                     ▼
  ┌──────────────────────────────────────┐
  │ Redis list "parcel-images"           │  bộ đệm cho cold start (≥ 9,000 ảnh)
  │ (StatefulSet / Memorystore)          │  tín hiệu scale = độ dài list
  └──────────────────┬───────────────────┘
                     │ lấy theo batch động (≤ 256 ảnh hoặc ≤ ~20 ms)
                     ▼
  ┌──────────────────────────────────────┐
  │ classifier  (Deployment, 1× T4)      │  GPU-bound · ResNet-18 fp16 · resize/
  │ /ready chỉ đạt sau warm-up batch     │  normalize trên GPU · scale: KEDA queue
  └──────────────────┬───────────────────┘
                     │ nhãn + confidence
                     ▼
  ┌──────────────────────────────────────┐
  │ result-writer  (Deployment, async)   │  IO-bound · ~24 kết nối đồng thời
  └──────────┬───────────────────┬───────┘  scale: theo queue_depth
             ▼                   ▼
       WMS / DB            PLC băng chuyền (rẽ làn)
```
- Mỗi tầng là loại workload gì (Deployment …) và vì sao: cả ba tầng là **Deployment** vì đều là dịch vụ chạy liên tục, không giữ trạng thái (trạng thái nằm ở Redis và DB), cần rolling update và tự thay pod chết. Không dùng **Job** vì đây là luồng online liên tục chứ không phải mẻ việc có điểm kết thúc (Job chỉ dùng cho retrain, §7). Không dùng **serverless/scale-to-zero** vì cold start 45 s của tầng GPU lớn gấp hàng trăm lần SLO 200 ms. Không cần **InferenceService** (KServe): một model nhỏ, một phiên bản, batch tự viết là đủ; KServe hữu ích khi cần canary/nhiều model, có thể chuyển sang sau khi làm canary cho data drift. Redis là StatefulSet hoặc dịch vụ managed vì cần giữ dữ liệu khi restart.
- Scale theo tín hiệu nào: gateway theo CPU, classifier theo `queue_depth`, result-writer theo `queue_depth`. Vì sao classifier **không** scale theo CPU: CPU của pod classifier không phản ánh tải. Phần việc nặng chạy trên GPU, CPU chỉ gom batch và launch kernel, nên CPU gần như đứng yên dù hàng đợi đang dâng; ngay cả `GPU util` cũng gây hiểu lầm vì ở 200 rps nó chỉ ~1 %. Thứ khách hàng (băng chuyền) thực sự cảm nhận là **thời gian chờ**, và hàng đợi là thước đo trực tiếp của nó: hàng đợi dài = classifier không theo kịp, bất kể CPU/GPU đang bao nhiêu. Gateway thì khác — nó thật sự CPU-bound (decode Python), nên CPU là tín hiệu đúng cho nó.
- Bằng chứng S2: cùng trace, policy queue p95 chờ **1 s** vs policy CPU **110 s**: worker trong S2 là IO-bound, bận 100 % cũng chỉ dùng 15 % CPU, nên policy kiểu HPA nhắm 60 % CPU tính ra luôn cần đúng 1 worker và **không scale lần nào** (0 lần) trong khi hàng đợi lên hàng trăm việc — 92 % task vượt SLO 2 s. Policy theo hàng đợi nhìn thẳng vào việc đang chờ nên scale 12 lần và giữ 0 % vượt SLO, chỉ tốn thêm 57 worker-giây (193 → 250). Pod classifier giống hệt worker IO-bound đó ở góc nhìn của CPU: nó "chờ" GPU, nên HPA theo CPU sẽ mù y như vậy.

## 5. GPU
- Loại và số lượng: 1 × T4. Vì sao: (1) tải chỉ dùng ~0.8 % một T4 ở peak (~2.5 % nếu tải gấp 3) — GPU lớn hơn (L4, A100) chỉ là trả tiền cho công suất ngồi không; (2) T4 có Tensor Core fp16 nên AMP chạy được, và đây chính là GPU tôi đã đo ở S1 (×15 infer khi dùng fp16 + batch lớn), nên số liệu sizing không phải ngoại suy sang kiến trúc khác; (3) 16 GB VRAM thừa cho ResNet-18 (weights ~45 MB fp32) + batch 256 ảnh 64×64; (4) T4 là GPU rẻ nhất phổ biến trên GKE ($0.35/giờ). Một GPU đủ về công suất; số GPU thứ hai, nếu có, là để chịu lỗi chứ không phải để tăng throughput (§8).
- Chia sẻ: time-slicing (T4 không hỗ trợ MIG). Vì sao không dedicated / MPS: **dedicated** nghĩa là trả trọn một T4 cho 0.8 % mức dùng — lãng phí ~99 %. **MPS** cho phép kernel của nhiều process chạy đồng thời thật sự và chia SM rõ ràng hơn, nhưng các client MPS chung một server: một client bị lỗi nặng có thể kéo theo các client khác, và trên Kubernetes cần cấu hình device plugin riêng phức tạp hơn. Với tải nhỏ như của tôi, lợi ích thông lượng của MPS không đáng so với độ phức tạp đó. **Time-slicing** (device plugin chia 1 GPU thành nhiều `nvidia.com/gpu` ảo) cho các team khác đặt workload nhỏ lên cùng T4, đơn giản. Cái giá phải chấp nhận: time-slicing **không cách ly bộ nhớ và không cách ly hiệu năng** — workload team khác chạy kernel lớn sẽ làm p95 của tôi giật (nhưng p95 9 ms ở S1 còn cách SLO 200 ms rất xa), và một workload khác dùng hết VRAM có thể làm pod của tôi OOM. Nên giới hạn số slice (ví dụ 4/GPU), chỉ ghép với workload serving nhỏ đã biết VRAM, và có metric DCGM để phát hiện.
- Nhiều team dùng chung, quota (Kueue): dịch vụ classifier là tải production luôn bật, nên được **quota cố định không bị lấy lại** (một slice GPU, PriorityClass cao) trong một ClusterQueue của team. Các việc theo mẻ — retrain khi drift (§7), đánh giá model, thử nghiệm của team khác — đi qua `LocalQueue` của Kueue với nominal quota GPU riêng từng team, được **mượn** (borrowing) GPU rảnh của team khác ngoài giờ cao điểm, và bị preempt trước khi động tới slice serving. Như vậy retrain đêm có thể dùng trọn GPU khi ca đêm ít kiện, mà không bao giờ cướp GPU của dịch vụ đang phân loại kiện.

## 6. Manifest
- `classifier.yaml`: Deployment 1 GPU (`nvidia.com/gpu: 1`), readinessProbe `/ready` chỉ đạt khi weights đã nạp xong lên GPU, CUDA context và cuDNN đã khởi tạo, **đã chạy xong một batch warm-up** (để lần chọn kernel/autocast đầu tiên — phần làm cold start S1 từ 0.19 lên 0.34 s ở tag `amp` — không rơi vào request thật), và đã kết nối được Redis. Trước lúc đó Service không gửi việc cho pod, nên một pod đang khởi động không bao giờ "nhận rồi treo" request. startupProbe cho phép cold start ~120 s vì cold start ước lượng 45 s có thể dài hơn nhiều khi node mới phải kéo image vài GB; `failureThreshold: 24 × periodSeconds: 5 = 120 s` cho biên ~2.7× quanh ước lượng. startupProbe chặn livenessProbe cho tới khi khởi động xong — nếu không có nó, liveness sẽ giết pod đang kéo image chậm, pod khởi động lại từ đầu và mãi mãi không Ready (vòng lặp CrashLoop).
- `scaling.yaml`: KEDA theo độ dài hàng đợi cho classifier, HPA CPU cho gateway. Vì sao chọn ngưỡng `listLength: 500`: với KEDA, `listLength` là số việc đang chờ mục tiêu cho mỗi replica. 500 ảnh là lượng một replica xả trong ~21 ms ở X = 24,102 img/s, hoặc ~120 ms ở mức thận trọng batch 16 (4,240 img/s) — tức vẫn trong SLO 200 ms. Bình thường hàng đợi chỉ cỡ L ≈ 10 việc, nên khi vượt 500 nghĩa là có chuyện thật (classifier không theo kịp, đang bị chậm do chia GPU, hoặc pod chết), không phải dao động bình thường → không scale vô ích. `cooldownPeriod: 120` > cold start 45 s để không vừa tắt pod lại phải trả cold start lần nữa (cùng ý với cửa sổ giữ trong policy S2). Phải nói rõ: vì λ·T_cold = 9,000 > 500, scale-up này **không cứu được một đợt tải ngắn** mà là để hồi phục sau sự cố/backlog kéo dài. Còn thiếu: một ScaledObject theo queue cho `result-writer` (cần 3 replica nếu tải ×3).

## 7. Khi nó hỏng
| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Ảnh mờ/chói ở một trạm | confidence < 0.6 theo trạm tăng đột biến | Model vẫn trả nhãn cho ảnh hỏng — chỉ là sai và kém tự tin, nên metric hệ thống (latency, lỗi) không thấy gì. Tính tỷ lệ confidence thấp **theo từng trạm** (label `station_id`) và so với các trạm khác: nếu chỉ một trạm tăng thì lỗi là camera/đèn, không phải model. Phản ứng: với kiện có confidence < 0.6, không rẽ tự động mà đẩy sang làn kiểm tra tay (sai một kiện tốn hơn chậm một kiện); cảnh báo đội bảo trì kèm ảnh mẫu của trạm đó; gateway có thể kiểm tra độ mờ/độ sáng rẻ trên CPU để báo sớm trước cả khi model chạy. |
| Burst lúc đổi ca nhanh hơn cold start | queue_depth, p95 chờ vượt SLO | Lúc đổi ca nhiều trạm cùng bật lại → tải nhảy trong vài giây, nhanh hơn cold start 45 s. Classifier không cần scale vì 1 T4 dư ~100× công suất; nơi dễ vỡ là gateway (cold 10 s) và result-writer. Phản ứng: biết trước giờ đổi ca nên **scale theo lịch** (KEDA cron trigger nâng `minReplicas` gateway vài phút trước giờ đổi ca), giữ sẵn replica ấm, hàng đợi Redis hấp thụ đỉnh. Nếu hàng đợi vẫn vượt ngưỡng: classifier giảm cửa sổ gom batch để ưu tiên latency, và kiện vượt SLO đi làn tay thay vì chặn băng chuyền. |
| Data drift: loại nhãn/kiện mới | phân bố lớp lệch, tỷ lệ sửa tay tăng | Drift không gây lỗi kỹ thuật nên phải đo bằng kết quả nghiệp vụ: so phân bố lớp dự đoán theo ngày với tuần trước, theo dõi tỷ lệ nhân viên sửa tay nhãn ở cuối băng. Phản ứng: ảnh bị sửa tay là dữ liệu có nhãn miễn phí → lưu lại, chạy retrain như một Job qua Kueue (ban đêm, mượn GPU rảnh), kiểm tra lại agreement/accuracy như guard của S1, rồi **canary** model mới trên ~5 % trạm, so tỷ lệ sửa tay với model cũ trước khi bật cho toàn bộ. |
| GPU node lỗi (Xid/ECC), OOM | DCGM Xid, pod restart, readiness fail | Khi GPU lỗi, pod vẫn Running nhưng mọi lệnh CUDA lỗi → livenessProbe phải gọi một lần inference thật chứ không chỉ trả 200. readiness fail → Service rút pod, việc chờ ở Redis không mất. Phản ứng: taint/cordon node có lỗi Xid để scheduler đưa pod sang node GPU khác (mất ~45 s cold start, trong đó ~9,000 ảnh dồn vào hàng đợi); trong khoảng đó, một consumer CPU dự phòng (ONNX trên CPU, chậm hơn nhiều) xử lý một phần, phần còn lại đi làn tay. Với OOM do time-slicing: kiểm tra VRAM của workload ghép chung, giảm số slice. |

## 8. Chi phí
- Giá T4 on-demand (GCP): $0.35/giờ.
- GPU-giờ/ngày: tối thiểu 24, peak 24 (1 GPU chạy cả ngày).
- Request/ngày ≈ 200/3 rps × 86,400 ≈ 5.76 triệu → **≈ $0.0015 / 1,000 request** (chỉ tính GPU).
- Phương án rẻ hơn và cái giá phải trả:
  - **Gom chung GPU với team khác (time-slicing)** — rẻ nhất về thực chất. Tôi chỉ dùng ~1 % T4; nếu 4 dịch vụ nhỏ cùng ghép một T4 và chia đều, phần của tôi còn ~$2.1/ngày thay vì $8.4. Cái giá: không cách ly bộ nhớ/hiệu năng (§5), p95 dao động khi team khác chạy nặng, và sự cố của một team có thể ảnh hưởng tất cả.
  - **Spot/preemptible T4** — giá thường thấp hơn on-demand nhiều (cần tra giá spot GCP hiện tại cho vùng của mình). Cái giá: node có thể bị thu hồi bất kỳ lúc nào với cảnh báo rất ngắn, mỗi lần mất ~45 s cold start ≈ 9,000 kiện vào hàng đợi/làn tay. Chỉ chấp nhận được nếu có replica thứ hai ở node khác hoặc fallback CPU — mà như thế lại tốn thêm.
  - **CPU inference** (ResNet-18 ảnh 64×64 qua ONNX Runtime/OpenVINO) — bỏ hẳn GPU. ResNet-18 ở 64×64 chỉ khoảng 0.15 GFLOP/ảnh (≈ 1.8 GFLOP ở 224×224 × (64/224)²), 200 rps ≈ 30 GFLOP/s — trong tầm vài chục vCPU. Cái giá: latency mỗi ảnh cao hơn, chi phí tăng tuyến tính theo tải, và mất phần tối ưu đã làm ở S1 (fp16 Tensor Core, batch 256). Tôi **chưa đo** throughput CPU, nên đây là phương án cần thử trước khi quyết.
- Điểm hòa vốn giữa hai phương án (nếu có): giữa GPU và CPU inference. GPU là chi phí **cố định** $8.4/ngày cho tới ~24,000 img/s; CPU là chi phí **tuyến tính** theo tải. Gọi `r` = số ảnh/s một vCPU xử lý được (phải đo), `p` = giá một vCPU-giờ. Số vCPU cần ở peak = 200 / (r·ρ); CPU rẻ hơn khi `200 / (r·0.7) × p < 0.35`. Ví dụ, nếu giá vCPU cỡ $0.035/giờ (cần tra), hoà vốn ở ~10 vCPU, tức CPU chỉ rẻ hơn khi mỗi vCPU làm được ≥ 200 / (10 × 0.7) ≈ **29 ảnh/s** ở peak 200 rps. Nếu đo ra `r` thấp hơn mức đó thì GPU thắng; và vì CPU tăng theo tải còn GPU thì không, tải càng lớn (×3 → 600 rps cần `r` ≥ 86 ảnh/s) thì GPU càng thắng rõ. Ngoài ra GPU còn có thể giảm giá thực bằng cách gom chung, nên ở quy mô ×100 tôi giữ 1 T4 time-slicing, và để CPU làm đường fallback khi GPU hỏng chứ không phải đường chính.