# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: 111, Nguyen Van Hau (2A202603932) · Máy: ThinkPad T14 G4, 13th Gen Intel Core i7-1370P (20 logical CPUs), 15.7 GB RAM (CPU-only, không GPU rời) · Engine + phiên bản: llama.cpp b13070 (`llama-server`, `llama-bench`, `llama-perplexity`, `llama-quantize`)
Model: Qwen3-0.6B (tier `smoke`; đề bài dùng Qwen3-8B nhưng máy chỉ còn ~3.1–4.5 GB RAM trống lúc đo và repo không có sẵn file base logits 8B) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (llama.cpp b13070) với **Qwen3-0.6B-Q8_0**, `-np 4`, bố cục prompt A (đặt khối system + 18 tool schema cố định ở đầu, giờ và câu hỏi ở cuối). Dưới SLO dành cho CPU-only (`TTFT p95 ≤ 10.0 s`, `ITL ≤ 250 ms`), chỉ `-np 4` đạt knee tại **0.2** req/s (`-np 1` và `-np 2` đều vượt 10 s ở các mức tải đầu do hàng chờ Poisson), tuy nhiên để ITL p50 không vượt 250 ms (260 ms tại 0.20 req/s) nên vận hành ở mức ≤ 0.16 req/s (goodput 0.088 req/s). **Qwen3-0.6B-Q8_0** **qua** toàn bộ gate (KLD 0.0013, top-1 97.6 %, VN 22/30), còn `Qwen3-0.6B-Q4_K_M` tuy decode nhanh hơn (31.3 vs 17.3 tok/s) nhưng **trượt** cả cửa 1 lẫn cửa 3 nên không chọn.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.2 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 10.0 s · ITL ≤ 250 ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA): `bytes/token = 2 (K, V) × layers × kv_heads × head_dim × bytes_per_element`. Kết quả tính cho 5 config trong `data/configs/` với `f16` (2 byte/phần tử):
- `Qwen3-0.6B` và `Qwen3-1.7B` (28 layers, 8 kv_heads, head_dim 128): **114.688** B/token (**448.0** MiB tại `-c 4096`).
- `Qwen3-4B` và `Qwen3-8B` (36 layers, 8 kv_heads, head_dim 128): **147.456** B/token (**576.0** MiB tại `-c 4096`).
- `Qwen3-14B` (40 layers, 8 kv_heads, head_dim 128): **163.840** B/token (**640.0** MiB tại `-c 4096`).

Đối chiếu với `llama-server -v` trên `Qwen3-0.6B-Q4_K_M.gguf` ở `-c 4096`:
- `f16`: tính **448.00** MiB · server báo **448.0** MiB · lệch **+0.00 %**.
- `q8_0` (`-ctk q8_0 -ctv q8_0 -fa on`): tính **238.00** MiB · server báo **238.0** MiB · lệch **+0.00 %**.
- `q4_0` (`-ctk q4_0 -ctv q4_0 -fa on`): tính **126.00** MiB · server báo **126.0** MiB · lệch **+0.00 %**.

Lệch 0.00 % vì Qwen3 dùng full attention GQA thuần túy (không có sliding-window, không phải kiến trúc hybrid hay MLA), nên bộ nhớ KV tỉ lệ tuyến tính chính xác với `n_ctx`.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: bố cục B (đặt giờ ở đầu) sẽ chậm hơn A khoảng 10 lần vì token giờ thay đổi mỗi lượt làm mất prefix cache; kỳ vọng `--cache-reuse 256` sẽ dịch KV để cứu được B.

Kết quả đo thực tế (20 lượt, `-np 1`, `Qwen3-0.6B-Q4_K_M`):
- **A · reuse 0**: TTFT trung vị **1966** ms (`prompt_n` trung vị 42.5, `cache_n` trung vị 2990).
- **B · reuse 0**: TTFT trung vị **33029** ms (`prompt_n` trung vị 3018.5, `cache_n` trung vị 14).
- **B · reuse 256**: TTFT trung vị **28542** ms (`prompt_n` trung vị 3018.5, `cache_n` trung vị 14).

Thực tế B chậm hơn A gần **17 lần** (33.0 s vs 1.97 s), và `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn là 14, phải tính lại 3018.5 token). Nguyên nhân: cơ chế reuse chỉ bỏ qua token trong cache chứ không bỏ qua token mới ở đầu prompt, nên một token giờ bị đổi ở đầu đã chặn khớp toàn bộ phần sau. Thí nghiệm phụ `--trim-demo` (xoá ghi chú đầu prompt thay vì đổi token) xác nhận điều này: với `reuse 0` lượt mới mất **24467** ms (`prompt_n` 3000, `cache_n` 3), còn `reuse 256` giảm TTFT xuống **362** ms (`prompt_n` 1, `cache_n` 3002). Dự đoán ban đầu đúng ở ý A thắng B nhưng sai ở kỳ vọng `--cache-reuse 256` cứu được B.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): `max_mean_kld` ≤ **0.05**; `min_same_top_pct` ≥ **88** %; `max_vi_drop_pts` ≤ **5** điểm % so với BF16. Lý do: giữ phân phối token gần sát bản gốc BF16 đồng thời không làm giảm quá 5 điểm % độ chính xác trên 30 tác vụ tiếng Việt của Trợ lý Vận hành.

Đo bằng `llama-bench` (`-r 3`), `llama-perplexity --kl-divergence` (8 chunk × 512 token, base logits tự tính từ `Qwen3-0.6B-BF16.gguf`) và 30 task `vi_tasks.jsonl`:

| Bản | GiB | tg128 (tok/s) | pp512 (tok/s) | mean KLD | top-1 (%) | VN (/30) | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0.37 | 31.3 ± 2.0 | 165 | 0.0592 | 85.4 | 17 (56.7 %) | TRƯỢT |
| Qwen3-0.6B-Q8_0 | 0.60 | 17.3 ± 0.9 | 99 | 0.0013 | 97.6 | 22 (73.3 %) | QUA |
| Qwen3-0.6B-BF16 | 1.12 | 10.6 ± 0.5 | 112 | 0.0000 | 100.0 | 22 (73.3 %) | QUA |

Quant tăng tốc mạnh pha **decode** (`10.6 → 17.3 → 31.3` tok/s, vì decode bị nghẽn băng thông đọc trọng số từ RAM) nhưng không tăng tốc ổn định pha **prefill** (`112 → 99 → 165` tok/s, vì prefill bị nghẽn tính toán ma trận trên CPU và dao động nhiệt). `Q4_K_M` trượt cả 3 tiêu chí (KLD 0.0592 > 0.05, top-1 85.4 % < 88 %, điểm VN tụt 16.7 điểm % > 5), nên chọn **Qwen3-0.6B-Q8_0** (qua gate, giữ nguyên 22/30 câu tiếng Việt như BF16 và nhanh hơn BF16 63 % ở decode).

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo open-loop Poisson với `Qwen3-0.6B-Q8_0` (`seed 22`, 12 request mỗi mức rate `0.06, 0.08, 0.10, 0.13, 0.16, 0.20` req/s, `n_predict 32`, `ignore_eos`, `-c = 4096 × -np`, đã warm-up đủ mọi slot). Vì chạy trên CPU (1 request một mình mất TTFT ~2.34 s, e2e ~6.38 s), SLO được đặt trước khi đo là **TTFT p95 ≤ 10.0 s** và **ITL ≤ 250 ms**.

- **`-np 1`**: knee **không đạt** (`None`). Ngay ở `0.060/s`, p95 TTFT đã là **11.38** s (do các cụm đến gần nhau theo phân phối Poisson phải xếp hàng sau 1 slot), tăng dần lên **22.27** s ở `0.200/s` (hàng chờ dài ra, `stable = False`). Đổi lại ITL p50 rất ổn định ở **105–115** ms.
- **`-np 2`**: knee **không đạt** (`None`). Các mức `0.060–0.160/s` có p95 TTFT dao động **10.42–12.13** s (nhỉnh hơn ngưỡng 10 s; riêng `0.200/s` xuống 6.61 s nhưng hàm `knee()` dừng tại mức miss đầu tiên). ITL p50 tăng gần gấp đôi lên **172–221** ms, goodput tối đa đạt **0.184** req/s tại `0.200/s`.
- **`-np 4`**: knee đạt **0.2** req/s (p95 TTFT từ **2.74** s đến **5.10** s across toàn bộ các mức tải, luôn dưới SLO 10 s và hàng chờ ổn định). Tuy nhiên, thêm slot làm chi phí mỗi bước decode tăng: ITL p50 ở tải nhẹ (`0.060/s`) là **200** ms và tăng lên **260** ms tại `0.200/s` (vượt ngưỡng ITL 250 ms nên goodput tại `0.200/s` giảm còn 0.078 req/s, thấp hơn mức **0.088** req/s tại `0.160/s`).

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề**: dùng `Qwen3-0.6B` (`smoke` tier) thay cho `Qwen3-8B` do máy chỉ còn ~3.1–4.5 GB RAM trống và không có file base logits 8B; với 8B trên CPU, thời gian phục vụ sẽ lâu hơn ~10–13 lần và knee giảm tương ứng.
- **Chạy CPU-only**: không có GPU rời nên TTFT đơn lẻ đã > 2 s, buộc phải nâng SLO lên `10.0 s / 250 ms` thay cho mặc định `2.0 s / 100 ms`.
- **Cỡ mẫu nhỏ**: sweep dùng 12 request/mức rate (p95 của 12 giá trị chính là giá trị lớn nhất, dễ bị răng cưa bởi một cụm Poisson); `llama-bench` lặp 3 lần; KLD đo trên 8 chunk × 512 token văn bản LogiX tự sinh; cửa 3 chỉ có 30 câu tiếng Việt; cửa 2 (long-context needle) chưa đo.
- **Môi trường nền**: laptop Windows chạy đồng thời các tiến trình khác và giới hạn nhiệt CPU có thể gây dao động tốc độ prefill/decode giữa các lượt đo.
