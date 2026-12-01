# S2 · Một cụm trên laptop

> Laptop: Windows 11, Python 3.14.10 (bản có GIL), 16 CPU logic. `n_workers = 8`.
> Dự đoán lưu và commit trước khi đo: [`predictions.yaml`](predictions.yaml) (commit `372e739`, 21:48).
> Số đo: [`results/s2/matrix.json`](../../results/s2/matrix.json), [`scale_w1_processes.json`](../../results/s2/scale_w1_processes.json), [`shard.json`](../../results/s2/shard.json), [`autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json), [`results/s2.json`](../../results/s2.json).

## 1. Dự đoán so với số đo (speed-up so với tuần tự, 8 worker)

| | threads đoán → đo | processes đoán → đo | async đoán → đo |
|---|---|---|---|
| W1 Python thuần | 1 → 1.00 | 5 → 2.10 | 1 → 0.96 |
| W2 sha256 (C) | 4 → 6.54 | 5 → 2.52 | 1 → 0.99 |
| W3 gọi IO 60 ms | 7 → 7.89 | 6 → 5.35 | 8 → 8.17 |

Kích thước việc (từ `lab/s2/measure.py`): W1 và W2 mỗi loại chỉ có **16 task**, W3 có 96 task. Tuần tự: W1 1.557 s (~97 ms/task), W2 1.357 s (~85 ms/task), W3 6.581 s (~69 ms/call).

### Các ô tôi đoán sai và vì sao
- W1 processes (đoán 5, đo 2.10): tôi đúng ở chỗ processes né được GIL, nhưng quên chi phí khởi động. Trên Windows chỉ có `spawn`: mỗi worker là một trình thông dịch Python mới, phải import lại `lab.s2.*` rồi mới nhận việc; task và kết quả còn phải pickle qua pipe. Với 16 task × ~97 ms, 8 worker lý tưởng chỉ cần 2 lượt ≈ 0.19 s, nhưng đo được 0.74 s → **~0.55 s là overhead** (khởi động pool + truyền dữ liệu), lớn gấp ~3 lần phần việc thật. Việc càng ngắn, overhead cố định này càng chiếm tỷ trọng lớn.
- W2 threads (đoán 4, đo 6.54): tôi đoán đúng hướng (hashlib nhả GIL) nhưng quá thận trọng. `h.update()` trên khối 1 MB nhả GIL trong suốt thời gian băm (CPython nhả GIL với dữ liệu > 2 KB), nên gần như 100 % thời gian của W2 chạy ngoài GIL — 8 thread chạy song song thật trên 8 trong 16 core logic. Thread lại không phải khởi động interpreter hay pickle gì, chung bộ nhớ nên `_BLOCK` không phải copy. Không đạt 8× vì 16 task chia 2 lượt, vẫn còn một chút GIL ở đầu/cuối mỗi task, và băng thông bộ nhớ/tần số turbo giảm khi nhiều core cùng chạy.
- W2 processes (đoán 5, đo 2.52): cùng lý do với W1 processes — 8 process `spawn` tốn khởi động trong khi tổng việc chỉ 1.36 s. Phần việc song song lý tưởng ~0.17 s, đo được 0.54 s → ~0.37 s overhead. Với W2 thì processes còn thua threads (0.54 s vs 0.21 s), vì việc đã song song được bằng thread mà không tốn gì; processes chỉ đáng khi code giữ GIL (như W1).
- W3 processes (đoán 6, đo 5.35) và async (đoán 8, đo 8.17): gần đúng. Processes thấp hơn threads (5.35 vs 7.89) vẫn do khởi động 8 process trên một việc chỉ ~0.8 s. Async vượt nhẹ 8× vì baseline tuần tự mỗi call tốn ~69 ms (60 ms chờ + mở/đóng socket); với 8 call song song, cả phần overhead kết nối cũng chồng lên nhau, nên 0.805 s gần sát mức lý tưởng 96 × 60 ms / 8 = 0.72 s.

### Lần chạy đầu bị lỗi gì và tôi sửa thế nào
- `PicklingError` ở `run_processes`: code gốc gửi `lambda t: fn(*t)` vào `ProcessPoolExecutor.map`. Process con dưới `spawn` không chung bộ nhớ với process cha, nên hàm phải được pickle — mà pickle lưu hàm theo tên module + tên hàm để process con import lại; lambda không có tên import được nên không pickle được. Sửa (commit `ecf0cbd`): thêm hàm top-level `_call(fn, t)` trong `executors.py` và gọi `ex.map(_call, [fn] * len(tasks), tasks)`; `fn` là hàm top-level trong `workloads.py` nên pickle được.
- `demo_spawn.py` dưới spawn: code gốc tạo pool ở cấp module. Với `spawn`, mỗi process con chạy lại (import) file chính, nên mỗi con lại cố tạo pool của chính nó trước khi khởi động xong → lỗi kiểu "An attempt has been made to start a new process before the current process has finished its bootstrapping phase" (hoặc `BrokenProcessPool`). Trên Linux dùng `fork` thì con không chạy lại module nên không lỗi — đó là lý do đề nói "chạy được trên vài máy Linux, vỡ trên Windows/macOS". Sửa: đưa `set_start_method("spawn")` và phần tạo pool vào trong `if __name__ == "__main__":`, giữ nguyên start method.
- `run_async`: hàm ban đầu chỉ `raise NotImplementedError`. Tôi cài đặt bằng `asyncio.Semaphore(n)` để mỗi lúc tối đa `n` coroutine đang chờ socket, và `asyncio.gather(...)` để giữ đúng thứ tự kết quả theo task. Đây là cách duy nhất async giúp được ở W3; còn W1/W2 chạy CPU trong coroutine (`_cpu_in_loop`) thì event loop bị chặn và không có gì chạy chồng lên được (0.96× / 0.99×).

## 2. Amdahl · W1 với processes

| n | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| thời gian (s) | 1.917 | 1.066 | 0.664 | 0.631 |
| S(n) | 1.00 | 1.80 | 2.89 | 3.04 |

Fit `S(n) = 1 / (s + (1−s)/n)` theo bình phương tối thiểu: **s ≈ 0.21** → trần speed-up ≈ 1/s ≈ 4.8×.

- Phần không song song được gồm những gì: (1) khởi động pool — dưới `spawn` trên Windows, mỗi process là một interpreter mới phải import lại module; riêng n = 1 đã mất 1.917 s so với 1.557 s chạy tuần tự, tức ~0.36 s chỉ để có một worker; (2) pickle task/kết quả qua pipe và process chính phải thu kết quả về; (3) độ hạt của việc: 16 task chia cho 8 worker là đúng 2 lượt, không chia nhỏ hơn được; (4) có thể thêm hiệu ứng phần cứng khi nhiều core cùng chạy (16 core logic có thể chỉ là 8 core vật lý có SMT, turbo giảm) — cái này tôi chưa đo riêng. Lưu ý là mô hình Amdahl không khớp hoàn toàn: S(2) và S(4) đo được cao hơn đường fit (1.65 / 2.45), còn S(8) thấp hơn (3.24). Tức là "phần tuần tự" ở đây không phải một tỷ lệ cố định mà là **overhead tăng theo số process** (mỗi process thêm một lần spawn), nên đi từ 4 → 8 gần như không được gì (0.664 → 0.631 s).
- `s` nói gì cho việc chọn số process trong S3: với việc Python giữ GIL kiểu W1, thêm process sau khoảng 4 gần như không được gì (2.89× → 3.04×, trần ~4.8×) mà vẫn tốn thêm CPU và RAM. Nên mỗi pod/worker chỉ chạy khoảng 4 process, và scale bằng thêm replica thay vì nhồi thêm process vào một máy. Vì phần lớn `s` là overhead khởi động chứ không phải việc tuần tự thật, cần giữ pool sống lâu (persistent worker, không tạo pool cho mỗi request) và cho mỗi worker việc đủ lớn để overhead được chia nhỏ — giống đúng vấn đề cold start ở bậc 6.

## 3. Chia dữ liệu (shard)

6000 kiện / 4 process: xử lý đúng 1 lần 6000, trùng 0, mất 0, imbalance 1.02× (1535 / 1474 / 1464 / 1527).

- Lỗi 1 (vì sao `hash()` sai khi các process không chung bộ nhớ): `hash()` của `str` trong Python được ngẫu nhiên hoá theo từng process (`PYTHONHASHSEED`, chống tấn công hash-flooding). Với `spawn`, mỗi worker là một interpreter mới với seed riêng, nên cùng chuỗi `"HCM"` cho `hash()` khác nhau ở mỗi process. Mỗi worker tự tính `shard_of` trên danh sách đầy đủ và giữ phần của mình theo một bảng chia khác nhau → có kiện được hai worker cùng nhận (trùng), có kiện không worker nào nhận (mất). Sửa: dùng `zlib.crc32(key.encode()) % n` — hàm băm xác định, cho cùng kết quả ở mọi process, mọi máy, mọi lần chạy.
- Lỗi 2 (vì sao chia theo kho bị lệch): khoá cũ là `parcel_id.split("-")[0]`, tức là mã kho. Chỉ có 8 kho, phân bố rất lệch: trong `distdata.py`, HCM chiếm 9/20 = 45 % số kiện và HN 5/20 = 25 %. Mọi kiện của cùng một kho đều dồn vào cùng một worker, nên worker nhận HCM phải gánh ít nhất ~2700/6000 kiện (≥ 1.8× mức trung bình 1500), chưa kể các kho khác va chạm vào cùng shard; 8 khoá cho 4 worker cũng quá ít để chia đều. Sửa: khoá theo toàn bộ `parcel_id` (6000 khoá khác nhau) → crc32 phân tán đều: imbalance 1.02×, thời gian mỗi worker 0.80–0.85 s.

## 4. Autoscale · policy CPU (A) vs policy hàng đợi (B)

Cùng trace (seed 1906), T_cold = 0.19 s lấy từ `results/s1.json`:

| | p95 chờ (s) | tỷ lệ vượt SLO 2 s | worker-giây | task-giây trễ | chi phí | số lần scale |
|---|---:|---:|---:|---:|---:|---:|
| A · cpu | 110 | 92.0% | 193 | 79865 | 16166 | 0 |
| B · queue | 1 | 0.0% | 250 | 0 | 250 | 12 |

Trên 6 seed công khai (`python run.py grade`), chi phí B so với policy tham chiếu: ×0.65, ×0.93, ×0.47, ×0.95, ×0.65, ×0.87.

- Vì sao policy CPU không phản ứng: việc của worker là IO-bound — theo `sim.py`, một worker bận 100 % chỉ dùng `CPU_PER_BUSY = 0.15` CPU. Policy kiểu HPA nhắm CPU 0.60, nên `ratio = cpu / 0.60` tối đa chỉ 0.25 → `desired = ceil(1 × 0.25) = 1`: nó luôn muốn đúng 1 worker, dù hàng đợi lên hàng trăm việc. Trong `autoscale_cpu_sim.json`, cột `cpu` đứng yên ở 0.15 từ t = 5 trong khi `waiting` tăng liên tục. Trace có 1529 task trong 90 s (đỉnh 60 task/s) trong khi 1 worker chỉ phục vụ 8 task/s → hàng đợi phải mất tới ~193 s mới xả hết, p95 chờ 110 s, 0 lần scale. Điểm mấu chốt: CPU không phải là thước đo tải của việc IO-bound; hàng đợi mới là thước đo.
- Policy B của tôi làm gì (giải thích `arrival`, `horizon`, `headroom`, cửa sổ giữ):
  - `arrival` — ước lượng tốc độ việc đến (task/s) = số việc vừa phục vụ trong giây gần nhất (`obs.running`) + tốc độ hàng đợi tăng giữa hai lần quyết định (`(waiting − waiting_trước) / 5`). Nếu chỉ nhìn `waiting` thì không biết hàng đợi đang dâng hay đang rút.
  - `horizon` — số giây tôi cho phép để xả backlog hiện có: `max(5, 0.5 × cold_s)`. Không nhỏ hơn một khoảng quyết định (5 s) để không phản ứng thái quá với một đợt nhỏ; tăng theo cold start vì worker mới chỉ giúp được sau `cold_s` giây, đòi xả trong thời gian ngắn hơn chỉ làm khởi động quá tay.
  - Số worker cần = `ceil(headroom × (arrival + waiting / horizon) / capacity)`: đủ để vừa theo kịp việc mới, vừa xả backlog trong `horizon`. `headroom = 1.2` là 20 % dư để bù sai số ước lượng và các đợt nhảy ngắn. Worker đang khởi động được tính vào `current = ready + starting`, nên không bị đếm thiếu (gọi thêm mãi) hay đếm hai lần.
  - Cửa sổ giữ — khi số cần giảm, giữ mức cao nhất đã khuyến nghị trong `0.5 × cold_s` giây gần nhất (cùng ý với cửa sổ 30 s của HPA). Tránh trường hợp vừa tắt worker xong thì đợt tiếp theo tới và lại phải trả cold start.
- Đánh đổi: B tốn thêm worker-giây nhưng tổng chi phí thấp hơn vì: chi phí = worker-giây + 0.2 × task-giây chờ quá SLO. A tiết kiệm worker (193 so với 250, −57) nhưng để khách chờ 79865 task-giây quá SLO → phạt 15973, gấp ~280 lần số worker-giây tiết kiệm được. B trả thêm 57 worker-giây để giữ 0 % vượt SLO. Khi việc đến nhiều hơn khả năng phục vụ, mỗi giây chậm scale tạo ra phạt tăng theo cả số việc lẫn thời gian chờ, nên trả tiền cho worker luôn rẻ hơn.
- Điều gì xảy ra nếu T_cold = 40 s: tôi replay lại bằng `sim.py` với policy của mình trên seed 1906: chi phí 250 → **4948**, worker-giây 250 → 635, task-giây trễ 0 → 21567, tỷ lệ vượt SLO 0 % → 90 %, p95 chờ 1 → 24 s (policy A vẫn 16166 vì nó không bao giờ scale). Lý do: (1) worker xin ở t = 5 chỉ Ready ở t = 45 — gần nửa trace 90 s — nên trong lúc đó chỉ có 1 worker chạy và hàng đợi dâng tới ~600 việc; (2) trong suốt 40 s khởi động, worker đã tốn tiền mà chưa phục vụ gì; (3) đợt tải ngắn hơn 40 s gần như không thể đáp ứng bằng scale-up — đến lúc worker sẵn sàng thì đợt đó đã qua. Với cold start dài, chi phí bị chi phối bởi phạt trễ chứ không còn bởi worker-giây (trên seed công khai cold 40 s: tôi ×0.87–0.95 so với tham chiếu, còn cold 10 s là ×0.47–0.65 — tức là ở 40 s mọi policy đều kém, lợi thế của tôi nhỏ lại). Cách thực tế: giữ mức tối thiểu cao hơn/warm pool, scale sớm hơn theo xu hướng `arrival` thay vì theo backlog, và quan trọng nhất là giảm chính T_cold (image nhỏ, model nạp sẵn) — đó là lý do cold start từ S1 là đầu vào của S3.
