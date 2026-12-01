# S1 · Stack phần mềm/phần cứng trên máy đo

> Nguồn: [`results/env.json`](../../results/env.json) và `nvidia-smi` trên Colab.

## Chuỗi từ phần cứng đến framework

| Tầng | Thành phần trên máy của tôi | Vai trò |
|---|---|---|
| Phần cứng | Tesla T4, 15360 MiB, compute capability 7.5 (`sm_75`) | GPU kiến trúc Turing, có Tensor Core fp16/int8 (đó là thứ AMP tận dụng ở lượt `amp`), 16 GB GDDR6 chứa weight, activation và batch. Compute capability 7.5 quyết định GPU chạy được mã máy (SASS) của kiến trúc nào. |
| Driver | NVIDIA 580.82.07 (hỗ trợ CUDA tối đa 13.0) | Kernel module + `libcuda.so` (driver API) do máy chủ cài, không nằm trong wheel. Driver quản lý bộ nhớ GPU, context, lập lịch kernel, và JIT PTX → SASS nếu cần. Phiên bản driver đặt **trần** cho CUDA runtime được phép dùng: 580 → tối đa CUDA 13.0. |
| CUDA runtime | 13.0 (đi kèm wheel `torch 2.14.1+cu130`) | `libcudart` + cuBLAS… đóng gói sẵn trong wheel PyTorch (không phải CUDA toolkit cài trên máy). Đây là API mà PyTorch gọi (`cudaMalloc`, `cudaMemcpyAsync`, launch kernel, stream); runtime gọi xuống driver. Hậu tố `cu130` của wheel nói wheel cần runtime 13.0, nên driver phải ≥ mức hỗ trợ 13.0. |
| Thư viện | cuDNN 92800 | cuDNN 9.28.0 (mã hoá `major·10000 + minor·100 + patch`). Chứa các kernel conv / batchnorm / pooling đã tối ưu theo kiến trúc; ResNet-18 dành phần lớn thời gian ở đây. Lần chạy đầu tiên cuDNN chọn thuật toán/kernel — một phần của cold start. cuBLAS (cũng trong wheel) lo lớp `fc` và matmul. |
| Framework | PyTorch 2.14.1 + torchvision | Tensor, autograd, `torch.autocast`/`GradScaler`, `DataLoader`; dispatch mỗi op (`aten::conv2d`…) sang kernel cuDNN/cuBLAS hoặc kernel CUDA tự viết của PyTorch. torchvision cung cấp kiến trúc ResNet-18 (`ParcelNet` kế thừa từ đó). Mỗi op Python → một hay vài lần launch kernel; overhead đó là nút thắt train ở batch 16. |
| Ứng dụng | `lab/s1/pipeline.py` (ResNet-18), Python 3.13.16, 2 vCPU | Code tôi tối ưu: dataset uint8, tiền xử lý trên GPU, vòng train/infer. Chạy trên 2 vCPU — CPU host là thứ xếp kernel và nạp dữ liệu, nên số vCPU giới hạn trực tiếp throughput (xem `workers2` trong [OPTIMISE.md](OPTIMISE.md)). |

```
┌──────────────────────────────────────────────────────────────┐
│ pipeline.py  (ResNet-18, Python 3.13.16, 2 vCPU)             │  ← code của tôi
├──────────────────────────────────────────────────────────────┤
│ PyTorch 2.14.1 + torchvision   (autograd, autocast, ops)     │  ┐
├──────────────────────────────────────────────────────────────┤  │ nằm trong
│ cuDNN 9.28.0  ·  cuBLAS        (kernel conv / matmul)        │  │ wheel pip
├──────────────────────────────────────────────────────────────┤  │ (+cu130)
│ CUDA runtime 13.0  (libcudart)                               │  ┘
╞══════════════════════════════════════════════════════════════╡  ← ranh giới hay vỡ #1:
│ NVIDIA driver 580.82.07  (libcuda + kernel module,           │     runtime ≤ mức driver hỗ trợ
│                           hỗ trợ tối đa CUDA 13.0)            │  ← do máy chủ/Colab cài
╞══════════════════════════════════════════════════════════════╡  ← ranh giới hay vỡ #2:
│ Tesla T4 · Turing · sm_75 · 15360 MiB                        │     SASS/PTX phải khớp sm_75
└──────────────────────────────────────────────────────────────┘
```

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

- Lỗi gặp phải: `import torch` vẫn chạy, nhưng khi khởi tạo CUDA thì PyTorch báo cảnh báo dạng `UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version …)` và `torch.cuda.is_available()` trả về `False`; gọi `.to("cuda")` sẽ lỗi `RuntimeError: … CUDA driver version is insufficient for CUDA runtime version` (mã `cudaErrorInsufficientDriver`, error 35). Với bench của lab, `pick_device()` không thấy CUDA nên dừng với thông báo "Section 1 needs a GPU" — dù `nvidia-smi` vẫn thấy T4 bình thường. Ví dụ trên máy tôi: wheel `cu13x` mới hơn 13.0 chạy trên driver 580 sẽ gặp lỗi này.
- Lỗi nằm ở tầng: ranh giới **CUDA runtime ↔ driver**. GPU và driver không hỏng; runtime đóng gói trong wheel yêu cầu driver API mới hơn bản `libcuda` hiện có. Lỗi xuất hiện lúc chạy (khi tạo CUDA context), không phải lúc cài đặt — `pip install` không kiểm tra driver.
- Cách kiểm tra/khắc phục:
  1. So hai số: `nvidia-smi` (dòng "CUDA Version: 13.0" góc phải trên = trần driver hỗ trợ) với `python -c "import torch; print(torch.__version__, torch.version.cuda)"` (runtime wheel cần). Runtime phải ≤ trần driver. Trên máy tôi: 13.0 ≤ 13.0 nên chạy được — `env.json` ghi `cuda_available: true`.
  2. Khắc phục cách dễ nhất (nhất là trên Colab, không tự nâng driver được): cài lại wheel build cho CUDA cũ hơn, ví dụ `pip install torch --index-url https://download.pytorch.org/whl/cu128` (hoặc `cu126`) — runtime 12.x chạy được trên driver 580.
  3. Nếu có quyền quản trị máy: nâng driver lên bản hỗ trợ CUDA mới hơn. Trên GPU datacenter còn có gói forward-compat (`cuda-compat`) cho phép runtime mới chạy trên driver cũ hơn, nhưng đó là ngoại lệ, không phải cách mặc định.
  4. Trong container: driver lấy từ **host** (NVIDIA Container Toolkit mount `libcuda` vào), còn runtime nằm trong image — nên một image `cu13x` có thể chạy tốt trên node này nhưng lỗi trên node có driver cũ. Phải chọn tag image/wheel theo driver của node.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU `sm_75` của tôi

- Điều xảy ra: driver, runtime đều khớp nên `torch.cuda.is_available()` vẫn là `True` và lúc import PyTorch có cảnh báo dạng `Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation. The current PyTorch install supports CUDA capabilities sm_90.` Chạy tới kernel đầu tiên (ví dụ `model.to("cuda")` hay forward đầu) sẽ lỗi `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`). Tức là cấp phát/copy bộ nhớ có thể thành công nhưng **không có kernel tính toán nào chạy được** — pipeline chết ngay ở bước đầu, không phải chạy chậm. Kiểm tra: `torch.cuda.get_arch_list()` (danh sách arch được build vào) so với `torch.cuda.get_device_capability()` → `(7, 5)`.
- Vì sao: kernel CUDA được build sẵn thành SASS (mã máy) cho từng kiến trúc cụ thể, cộng (tuỳ chọn) PTX (mã trung gian). SASS `sm_90` (Hopper) là tập lệnh của GPU đời mới; GPU Turing `sm_75` không thực thi được — SASS chỉ tương thích trong cùng major version và chỉ tiến lên, không lùi. PTX có thể được driver JIT cho GPU **mới hơn** arch đích, nhưng không JIT ngược xuống arch cũ hơn, vì PTX `compute_90` có thể dùng tính năng T4 không có (TMA, thread-block cluster, FP8, bf16 Tensor Core…). Nên một image chỉ có `sm_90` không có gì để chạy trên T4. Cách khắc phục: dùng image/wheel build có `sm_75` trong danh sách arch (`TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;9.0"` khi tự build); wheel PyTorch chính thức hiện vẫn build cho `sm_75` nên máy tôi chạy được. Lưu ý thêm: CUDA 13 đã bỏ hỗ trợ build cho các arch cũ hơn Turing, nên T4 gần như là GPU cũ nhất còn được hỗ trợ — khi chọn image cho node T4 phải kiểm tra điều này.
