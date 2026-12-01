# S1 · Tối ưu pipeline trên một GPU

> GPU: Tesla T4 (Colab, 2 vCPU). Số đo gốc: [`results/s1/`](../../results/s1/). Tag được export: `train-batch32` → [`results/s1.json`](../../results/s1.json).
> Mỗi tag đổi đúng một thứ so với tag trước; code từng tag nằm trong commit `S1: <tag>` (khớp `pipeline_sha`).

## Bảng tổng hợp (số từ `bench_*.json`)

| tag | đổi gì | train img/s | × | infer img/s | × | p50 ms | p95 ms | cold s | agreement | loss tail |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | — | 746 | 1.00 | 1320 | 1.00 | 4.42 | 5.70 | 0.28 | 1.000 | 1.888 |
| gpu-preproc | tiền xử lý PIL trên CPU → uint8 + resize/normalize trên GPU | 846 | 1.13 | 4256 | 3.22 | 3.32 | 4.09 | 0.18 | 0.997 | 1.862 |
| no-item | bỏ `loss.item()` mỗi step | 982 | 1.32 | 4240 | 3.21 | 3.32 | 3.83 | 0.19 | 0.997 | 1.855 |
| infer-batch | `INFER_BATCH` 16 → 256 | 987 | 1.32 | 9925 | 7.52 | 23.57 | 23.90 | 0.19 | 0.996 | 1.881 |
| amp | fp16 autocast + GradScaler (train), autocast (infer) | 1113 | 1.49 | 20397 | 15.46 | 7.72 | 8.81 | 0.34 | 0.995 | 1.875 |
| train-batch32 | `BATCH_SIZE` train 16 → 32 | 2225 | 2.98 | 24102 | 18.26 | 8.16 | 8.96 | 0.19 | 0.995 | 1.739 |
| workers2 | `NUM_WORKERS` 0 → 2 (từ bản amp) | 943 | 1.26 | 11964 | 9.06 | 7.30 | 11.26 | 0.31 | 0.995 | 1.875 |

Ngưỡng loss guard: ≤ 1.15 × 1.888 = 2.172.

Hai cột phụ tôi tính lại từ cùng các file JSON (`epoch_s / steps` và `Σ per_batch_ms` so với wall time của pass 2) để giải thích từng lượt:

| tag | ms / step train | infer: wall pass 2 | trong đó `infer_step` | phần còn lại (loader, H2D, `.cpu()`) |
|---|---:|---:|---:|---:|
| baseline | 21.4 | 1.515 s | 0.573 s (38 %) | 0.942 s (62 %) |
| gpu-preproc | 18.9 | 0.470 s | 0.422 s (90 %) | 0.048 s |
| no-item | 16.3 | 0.472 s | 0.424 s (90 %) | 0.048 s |
| infer-batch | 16.2 | 0.202 s | 0.184 s (91 %) | 0.018 s |
| amp | 14.4 | 0.098 s | 0.062 s (63 %) | 0.036 s |
| train-batch32 | 14.4 (step 32 ảnh) | 0.083 s | 0.065 s (78 %) | 0.018 s |
| workers2 | 17.0 | 0.167 s | 0.063 s (37 %) | 0.104 s |

## Profile baseline (trước khi sửa)

Số từ [`profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json): chờ dữ liệu **6.4 ms/step**, move+compute **17.5 ms/step**; Self CPU 1.114 s so với Self CUDA 0.456 s trên 35 step.

- Nút thắt tôi gọi tên trước khi sửa: pipeline bị **CPU-bound**, GPU phần lớn thời gian ngồi chờ. Nguồn lớn nhất là tiền xử lý từng ảnh trên CPU (`PIL.resize` 32→64 + `ToTensor` + `Normalize` trong `__getitem__`, `num_workers=0` nên chạy ngay trên process chính); nguồn thứ hai là overhead phía host mỗi step (launch kernel của batch 16 nhỏ + `loss.item()` ép đồng bộ).
- Bằng chứng nào trong profile cho tôi biết điều đó: (1) Self CPU 1.114 s ≈ 31.8 ms/step, gấp ~2.4 lần Self CUDA 0.456 s ≈ 13.0 ms/step → mỗi step GPU chỉ bận khoảng 13 / (6.4 + 17.5) ≈ 55 % thời gian; (2) 6.4 ms/step (~27 % step) là thời gian chỉ để lấy batch, trong lúc đó GPU không có việc gì; (3) phần "move+compute" 17.5 ms vẫn lớn hơn nhiều so với 13 ms GPU thật sự chạy, tức là trong phần compute cũng có khoảng CPU-side chờ/launch. Ở infer, 62 % wall time của pass 2 nằm ngoài `infer_step` — gần như toàn bộ là loader PIL.

## Từng lượt

### 1. gpu-preproc
- Nút thắt thấy được: chờ dữ liệu 6.4 ms/step do PIL resize + ToTensor + Normalize từng ảnh trên CPU; ở infer, 0.94 s / 1.52 s là thời gian ngoài model.
- Đổi gì: dataset trả thẳng tensor uint8 32×32 HWC đã nạp sẵn trong RAM; `ParcelNet` (ResNet-18, cùng `state_dict`) nhận uint8, tự `permute` → float → `F.interpolate` bilinear lên 64×64 → chuẩn hoá bằng buffer mean/std ngay trên GPU. Copy H2D giờ chỉ là uint8 32×32 (nhỏ hơn 16 lần so với float32 3×64×64), thêm `non_blocking=True`.
- Trước → sau: train 746 → 846 img/s; infer 1320 → 4256 img/s
- Vì sao (và vì sao infer tăng nhiều hơn train): việc tiền xử lý chuyển sang vài kernel GPU chạy cho cả batch, CPU không còn phải xử lý 16 ảnh lẻ bằng Python/PIL. Infer tăng mạnh hơn vì ở infer phần data chiếm tới 62 % wall time, còn model chỉ chạy forward (~4 ms/batch); bỏ được data thì gần như chỉ còn compute (90 % wall time là `infer_step`). Ở train, data chỉ ~27 % step, phần còn lại là forward + backward + optimizer step vẫn nguyên, nên trần cải thiện theo Amdahl chỉ khoảng 1.3× và đo được 1.13× (21.4 → 18.9 ms/step). Agreement giảm từ 1.000 xuống 0.997 vì bilinear của `F.interpolate` trên float không giống hệt PIL trên uint8 (PIL làm tròn về uint8 sau resize) — vẫn trên ngưỡng 0.98.

### 2. no-item
- Nút thắt thấy được: sau khi bỏ PIL, train vẫn bị host-bound: `loss.item()` mỗi step bắt CPU đợi GPU chạy xong toàn bộ step rồi mới được xếp kernel của step kế tiếp, nên CPU và GPU chạy nối tiếp thay vì chồng lên nhau.
- Đổi gì: lưu `loss.detach()` (tensor trên GPU) thay vì `.item()`; chỉ đồng bộ khi in log mỗi 100 step và một lần `torch.stack(...).cpu()` ở cuối epoch.
- Trước → sau: train 846 → 982 img/s; infer 4256 → 4240 img/s
- Vì sao: bỏ đồng bộ ẩn → CPU xếp trước kernel của step sau trong lúc GPU còn đang chạy step trước, nên thời gian launch được che bởi thời gian GPU chạy: 18.9 → 16.3 ms/step (−2.6 ms). Infer không đổi (−0.4 %, trong mức nhiễu) vì thay đổi chỉ nằm trong `train_one_epoch`; code infer giống hệt.

### 3. infer-batch
- Nút thắt thấy được: infer batch 16 có mỗi batch ~3.3 ms, tức ~0.21 ms/ảnh — một ResNet-18 trên ảnh 64×64 với 16 ảnh không đủ việc để lấp đầy 40 SM của T4; thời gian chủ yếu là overhead cố định mỗi batch (launch ~60 kernel, đồng bộ, copy nhỏ), và có 125 batch nên overhead lặp 125 lần.
- Đổi gì: `INFER_BATCH` 16 → 256 (train giữ nguyên).
- Trước → sau: infer 4240 → 9925 img/s; p95 3.83 → 23.90 ms
- Vì sao, và đánh đổi throughput / latency: batch lớn chia overhead cố định cho 256 ảnh và cho GPU đủ phần tử để chạy song song: ~0.21 → ~0.092 ms/ảnh, chỉ còn 8 batch thay vì 125. Đổi lại, latency mỗi batch tăng 3.3 → 23.6 ms (×7) vì mỗi request giờ phải chờ cả batch 256 tính xong; ảnh trong một batch cùng nhận kết quả muộn hơn. Throughput tăng 2.3× nhưng latency tăng 7× — nghĩa là batch 16 đang lãng phí GPU, còn batch 256 đã bắt đầu gần bão hoà (tăng 16 lần số ảnh mà thời gian chỉ tăng 7 lần). Với dịch vụ có SLO thoải mái thì đây là đánh đổi tốt; với dịch vụ cần phản hồi từng ảnh trong vài ms thì không.

### 4. amp
- Nút thắt thấy được: sau infer-batch, infer đã compute-bound (91 % wall time là `infer_step`, 23.6 ms/batch) và đang chạy fp32 — T4 fp32 chỉ ~8 TFLOPS, trong khi Tensor Core fp16 ~65 TFLOPS mà chưa được dùng.
- Đổi gì: `torch.autocast("cuda", float16)` cho forward train + `GradScaler` để scale loss tránh underflow gradient fp16; `zero_grad(set_to_none=True)`; autocast cho `infer_step`.
- Trước → sau: train 987 → 1113 img/s; infer 9925 → 20397 img/s; p95 23.90 → 8.81 ms; cold 0.19 → 0.34 s
- Vì sao (và vì sao train tăng ít hơn infer): conv/matmul chạy bằng Tensor Core fp16, đồng thời activation fp16 giảm một nửa băng thông bộ nhớ → mỗi batch infer 23.6 → 7.7 ms (3×), throughput ×2.06 (thấp hơn 3× vì bây giờ phần ngoài model lại chiếm 37 % wall time). Train chỉ tăng 1.13× (16.2 → 14.4 ms/step) vì train batch 16 **không bị giới hạn bởi tính toán GPU** mà bởi overhead phía host mỗi step (launch kernel forward + backward + SGD cho từng tham số) — bằng chứng là lượt sau tăng batch gấp đôi mà ms/step gần như không đổi. AMP còn thêm việc cho CPU: các op cast của autocast, `scaler.scale`, `unscale_`/kiểm tra inf, `scaler.update`. Agreement 0.995 (fp16 làm vài ảnh sát biên bị đổi nhãn), vẫn trên 0.98. Cold tăng 0.19 → 0.34 s: lần gọi đầu tiên dưới autocast phải chọn/khởi tạo kernel fp16 (cuDNN/cuBLAS cho half); nhưng bản `train-batch32` có code infer giống hệt mà cold chỉ 0.19 s, nên phần lớn chênh lệch này có thể là nhiễu của một lần đo.

### 5. train-batch32
- Nút thắt thấy được: train batch 16 bị launch-bound — 14.4 ms/step là chi phí cố định phía host cho ~vài trăm kernel/step, GPU chưa bão hoà (Self CUDA ở profile chỉ ~13 ms/step dù fp32).
- Đổi gì: `BATCH_SIZE` train 16 → 32 (lr, optimizer, mọi thứ khác giữ nguyên).
- Trước → sau: train 1113 → 2225 img/s; loss tail 1.875 → 1.739
- Vì sao: số step giảm một nửa (625 → 313) nhưng thời gian mỗi step **không đổi** (14.38 → 14.36 ms) → throughput gần đúng ×2. Điều này xác nhận chẩn đoán: thời gian step do số lần launch quyết định chứ không do số ảnh; GPU vẫn còn chỗ trống ở batch 32. Loss tail tốt hơn vì gradient trung bình trên 32 ảnh ít nhiễu hơn với cùng lr 0.05 + momentum 0.9 (baseline batch 16 có loss nhảy tới 8–11 ở đầu epoch), nên dù ít step hơn mô hình vẫn hội tụ ổn định hơn; vẫn dưới ngưỡng guard 2.172. Lưu ý: so sánh loss giữa hai batch size khác nhau chỉ mang tính tham khảo vì tail là 20 % số step (63 vs 125 step) — cùng ~2000 ảnh cuối epoch.
- Ghi chú độ dao động: code infer giống hệt `amp` nhưng infer đo được 20397 vs 24102 img/s → chênh +18 % mà không đổi một dòng code infer nào. Thời gian trong `infer_step` thậm chí hơi cao hơn (p50 7.72 → 8.16 ms; Σ 0.062 → 0.065 s); chênh lệch nằm ở phần ngoài model (loader index/collate, H2D, `argmax().cpu()`: 0.036 → 0.018 s), tức là phía CPU của VM Colab dùng chung. Pass 2 chỉ có 8 batch / ~0.1 s wall time, nên vài chục ms jitter của CPU đã đủ đổi kết quả ~20 %. Kết luận: với bench này, chênh lệch infer dưới ~20 % giữa hai lần chạy đơn lẻ không đủ để kết luận; muốn so sánh chặt phải chạy lặp nhiều lần và lấy median. Các bước tôi giữ lại (gpu-preproc ×3.2, infer-batch ×2.3, amp ×2.1) đều lớn hơn mức nhiễu này nhiều.

## Thay đổi không giúp gì · workers2
- Dự đoán của tôi trước khi chạy: 
- Kết quả: so với `amp` (cùng code ngoài `NUM_WORKERS`): train 1113 → 943 img/s; infer 20397 → 11964 img/s; p95 8.81 → 11.26 ms
- Vì sao không giúp (gợi ý tự kiểm: Colab có 2 vCPU, dữ liệu đã là tensor uint8 trong RAM): sau gpu-preproc, `__getitem__` chỉ còn là index một tensor uint8 đã có sẵn trong RAM — gần như không tốn gì, nên không còn việc nặng nào để đẩy sang worker. Ngược lại, worker thêm chi phí: (1) mỗi batch phải được ghi vào shared memory và truyền qua queue giữa process, đắt hơn chính việc index; (2) máy chỉ có 2 vCPU, 2 worker tranh core với process chính — mà process chính chính là thứ đang làm nút thắt (launch kernel), nên bị chậm lại: train 14.4 → 17.0 ms/step; (3) không có `persistent_workers`, mỗi lần `iter(loader)` lại phải khởi động lại 2 process. Ở infer, pass 2 chỉ dài ~0.1 s nên chi phí khởi động worker chiếm phần lớn: `infer_step` vẫn 0.063 s như amp, nhưng phần ngoài model tăng 0.036 → 0.104 s (63 % → 37 % wall time là compute). p95 tăng chủ yếu vì batch đầu tiên 11.3 ms (các batch sau ~7.3 ms) — lúc đó worker vẫn đang khởi động/prefetch, tranh CPU với process chính. Worker chỉ có ích khi mỗi mẫu tốn CPU thật (decode JPEG, augment) và có core rảnh.

## Câu hỏi tự kiểm
- Nếu chỉ được sửa một thứ, tôi chọn: **gpu-preproc**. Ở baseline, 62 % wall time infer và ~27 % step train là chờ data PIL; nếu không gỡ cái này trước thì các tối ưu phía GPU (batch lớn, AMP) không có tác dụng vì GPU đang ngồi chờ CPU. Một mình nó đã cho infer ×3.2, train ×1.13, và cũng giảm cold start (0.28 → 0.18 s).
- Batch cho dịch vụ có SLO 200 ms: dùng **INFER_BATCH = 256 + AMP**: p95 đo được chỉ 8.96 ms/batch, ~4 % ngân sách, trong khi đạt ~24k img/s. Batch 16 thì latency thấp hơn (3.8 ms) nhưng mất hơn nửa throughput — vô ích khi SLO là 200 ms. Khi phục vụ thật, latency = thời gian chờ gom đủ batch + thời gian tính, nên cần đặt max-wait cho bộ gom batch (ví dụ ≤ 100–150 ms) để khi lưu lượng thấp batch vẫn được gửi đi trước khi hết SLO. Batch lớn hơn 256 có thể còn nằm trong SLO (ước tính tuyến tính 512 ≈ 16–18 ms) nhưng tôi chưa đo, nên không đề xuất.
- Cold start của tôi là bao nhiêu và gồm những phần nào: tag export `train-batch32`: **0.19 s** (`T_cold_s` = 0.192). Theo `run_infer` trong `bench.py`, con số này gồm: `build_model()` + `load_state_dict` từ checkpoint đã nằm trong RAM → `prepare_for_inference` (`.to(device).eval()`, copy weight lên GPU) → tạo iterator loader + lấy batch đầu → H2D → forward đầu tiên dưới autocast (gồm chọn kernel cuDNN/cuBLAS lần đầu) → `synchronize`. Nó **không** gồm `import torch`, khởi tạo CUDA context, tải dữ liệu `.npz`, hay đọc checkpoint từ đĩa — vì bench chạy infer ngay sau train trong cùng process nên những thứ đó đã nóng. Cold start của một container/pod mới thật sự sẽ lớn hơn nhiều (vài giây cho import torch + CUDA context + tải weight), cần đo riêng khi làm S3.