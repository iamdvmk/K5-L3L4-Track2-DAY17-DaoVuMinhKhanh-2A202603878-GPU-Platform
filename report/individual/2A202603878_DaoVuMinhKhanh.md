# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Đào Vũ Minh Khánh
- MSSV: 2A202603878
- Lớp: L3B
- Email: daovuminhkhanh@gmail.com
- Link repo bài nộp: https://github.com/iamdvmk/K5-L3L4-Track2-DAY17-DaoVuMinhKhanh-2A202603878-GPU-Platform
- Ngày học Day17 theo lịch lớp: 1/12/2026
- Môi trường S1 và laptop S2: S1 trên Google Colab, Tesla T4 (driver 580.82.07, torch 2.14.1+cu130, 2 vCPU); S2/S3 trên laptop Windows 11, Python 3.14.10, 16 CPU logic.
- Nguồn S1: số đo GPU của chính tôi trên Colab T4 (không dùng fixture).

## 2. Tóm tắt cách làm

Profile baseline: chờ dữ liệu 6.4 ms, compute 17.5 ms mỗi step · CPU 1.11 s, GPU 0.46 s. Nút thắt là tiền xử lý trên CPU, overhead, batch nhỏ, nên phải sửa lần lượt gpu-preproc → no-item → infer-batch → amp → train-batch32. Kết quả là infer 18.3×, train 3.0×, loss không tệ đi, agreement 0.995, workers2 không giúp, vì Colab chỉ có 2 vCPU. 
Cách chạy song song: matrix 8 worker: W1 chỉ processes giúp được (2.1×) · W2 threads 6.5× · W3 threads và async khoảng 8×, sửa lỗi pickle và spawn, viết async, Amdahl s ≈ 0.21, shard: sửa hash và khóa, imbalance 1.02.
Về policy scale: CPU: p95 110 s · queue: p95 1 s, nên phải scale theo hàng đợi chứ không theo CPU, vì công việc là IO-bound.
Về thiết kế: LogiX-VN, 200 rps, SLO 200 ms, X_gpu và T_cold lấy từ S1, policy queue lấy từ S2, 3 tầng; GPU chỉ bận khoảng 1% nên dùng 1 T4 time-slicing, s3 check 22/22.
Checkpoint: CP1–CP5 đã có đủ bằng chứng · grade 66–67/67 · phần TA chưa chấm

Giới hạn bằng chứng

- số đo trên Colab có dao động (cùng code infer mà đo được 20.4k và 24.1k)
- S1 đo lại từ đầu khi đổi máy
- per_replica_rps của gateway và result-writer, cùng cold_start_s 45 s của pod, là giả định chưa đo
- tải 200 rps là giả định

## 3. Kết quả và bằng chứng

### S1 — GPU
- Phân tích: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [s1.json](../../results/s1.json) (tag `train-batch32`: infer 24,102 img/s, p95 8.96 ms, T_cold 0.19 s)
- Tag: baseline → gpu-preproc → no-item → infer-batch → amp → train-batch32 → workers2 (thay đổi không giúp ích)
- Raw: [`results/s1/bench_*.json`](../../results/s1/), [profile baseline](../../results/s1/profile_baseline_summary.json), [env.json](../../results/env.json)

### S2 — Cụm worker
- [Dự đoán ban đầu](../../submission/s2/predictions.yaml) (commit `372e739`, trước matrix), [FINDINGS.md](../../submission/s2/FINDINGS.md), [s2.json](../../results/s2.json)
- Bằng chứng: spawn (`python run.py s2 spawn`), [matrix 12/12](../../results/s2/matrix.json), [scaling W1](../../results/s2/scale_w1_processes.json), [shard](../../results/s2/shard.json), [policy CPU](../../results/s2/autoscale_cpu_sim.json) vs [policy queue](../../results/s2/autoscale_queue_sim.json)

### S3 — Thiết kế scale
- [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md), manifest: [classifier.yaml](../../submission/s3/manifests/classifier.yaml), [scaling.yaml](../../submission/s3/manifests/scaling.yaml)
- Ứng dụng: phân loại ảnh kiện hàng LogiX-VN (dùng lại model S1). Tám câu hỏi nằm ở mục 1–8 của DESIGN.md.

## 4. Quyết định kỹ thuật

- Giữ batch train ở mức vừa phải (32), không tăng lên 128: bằng chứng commit 3bdd4e6 · loss 1.739, dưới ngưỡng 2.172 · loss guard áp dụng cho mọi tag, vì khi batch lớn thì số step trong một epoch giảm, kéo theo rủi ro cho loss.
Một con số tôi bảo vệ được trong vấn đáp: T_cold = 0.19 s, đo trong pass 1 trong bench.py, gồm thời gian nạp weights, prepare_for_inference và chạy batch đầu tiên, đơn vị giây, nếu bật torch.compile thì dự kiến tăng; nếu tính cả thời gian kéo image và khởi tạo CUDA của một pod thật thì cũng tăng, đó là lý do ở S3 giả định 45 s, có ảnh hưởng tới headroom λ·T_cold ở S3 và hành vi của policy ở S2.

## 5. Khó khăn và cách xử lý

- Tải CIFAR-10 từ server gốc ước tính ~50 phút → lấy file từ mirror Hugging Face, kiểm md5 `c58f30108f718f92721af3b95e74349a` khớp bản chính thức, không sửa `prepare_data.py`.
- Máy ảo Colab bị thu hồi khi đổi máy, mất kết quả S1 lần đầu → đo lại toàn bộ S1 từ baseline trên T4 mới, sao lưu Drive sau mỗi tag.
- Commit `S1: train-batch32` và `S1: workers2` ban đầu thiếu code `pipeline.py` → bổ sung ở commit `3bdd4e6`, `724473c`, `64639fd`; hash khớp `pipeline_sha` trong bench (f60878a3…, 41902cf2…).
- Lần đầu chạy matrix: `PicklingError` ở processes, async chưa viết → sửa `executors.py`, `demo_spawn.py`.

## 6. Tự đánh giá

- `python run.py grade`: 67/67 ; phần TA (33 điểm) chưa chấm.
- Công cụ AI: Claude, dùng để giải thích khái niệm, gợi ý code, kiểm tra repo/hash… Phần tôi tự kiểm chứng: 

## 7. Tài liệu tham khảo

- CIFAR-10 (Krizhevsky 2009), https://www.cs.toronto.edu/~kriz/cifar.html (md5 chính thức)
- Giá GPU GCP: https://cloud.google.com/products/compute/gpus-pricing
