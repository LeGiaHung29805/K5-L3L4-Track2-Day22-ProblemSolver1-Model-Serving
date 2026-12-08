# LAB 22 · Báo cáo phục vụ mô hình cho Trợ lý Vận hành

**Họ và tên** Lê Gia Hưng · **MSSV** 2A202603713 · **Lớp** Track2

Thực hiện cá nhân (1 người), ngày đo 08/12/2026. Máy Acer Nitro AN515-57 chạy Windows 10 build 19045, Intel Core i5-11400H (12 luồng), RAM khả dụng cho hệ điều hành 23,78 GiB, NVIDIA GeForce RTX 3050 Ti Laptop GPU 4 GiB, driver 572.70.

Chọn Qwen3-1.7B theo tier nhẹ của đề để đo trên GPU 4 GiB. Hai bước đầu dùng llama.cpp 1.1.0-dev, commit `59b716523`, bản đi kèm Ollama. File `Qwen3-1.7B-Ollama-Q4_K_M.gguf` lấy từ cache cục bộ của Ollama và khớp SHA-256 trong manifest (`3d0b7905…6f6ab6`). Cả hai bản llama.cpp trong bài dùng Vulkan với `GGML_VK_VISIBLE_DEVICES=1` để chọn GPU NVIDIA.

So sánh quant ngày 08/12/2026 dùng llama.cpp b12977 (commit `1579b0254`).

## Khuyến nghị

Chọn `Qwen3-1.7B-Q8_0-F16-attn.gguf` trên llama.cpp b12977 (Vulkan), bản duy nhất qua gate đã ghi trước. Với `-np 2`, knee đo được là **0,25 req/s**, TTFT p95 **1,38 giây**, ITL p50 **36,5 ms** và goodput **0,247 req/s**.

| Mục | Giá trị | Nguồn |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q8_0-F16-attn.gguf | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0,25 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL trung bình mỗi request ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Với attention của Qwen3, bytes/token = 2 × số layer × số KV head × kích thước head × số byte mỗi phần tử. Hai tensor K và V đều dùng cùng kiểu dữ liệu. Bảng dưới là bộ nhớ KV tính theo `f16`.

| Cấu hình | Bytes/token | MiB ở 4.096 token |
|---|---:|---:|
| Qwen3-0.6B | 114688 | 448 |
| Qwen3-1.7B | 114688 | 448 |
| Qwen3-4B | 147456 | 576 |
| Qwen3-8B | 147456 | 576 |
| Qwen3-14B | 163840 | 640 |

Với Qwen3-1.7B, `-c 4096 -np 1`, kết quả tính và số server cấp phát cùng là **448 MiB** ở `f16` và **238 MiB** ở `q8_0`. Cả hai lệch **0,00%**. Khi đổi kiểu cache sang `q8_0`, mỗi khối 32 phần tử dùng 34 byte, gồm giá trị lượng tử và hệ số tỉ lệ.

## 2 · Thứ tự prompt

Dự đoán trước khi đo là A sẽ có TTFT trung vị thấp hơn B ít nhất 3 lần vì khối system và mô tả công cụ tạo prefix ổn định. Hai biến thể B được dự đoán có TTFT cùng cỡ vì giờ thay đổi ngay đầu prompt, làm prefix khớp ngắn.

| Bố cục | Lượt đo | TTFT trung vị (ms) | `cache_n` trung vị | `prompt_n` trung vị |
|---|---:|---:|---:|---:|
| A, reuse 0 | 20 | 48 | 2990 | 42 |
| B, reuse 0 | 20 | 1144 | 14 | 3018 |
| B, reuse 256 | 20 | 1115 | 14 | 3018 |

Đo ở `-np 1`, giới hạn sinh 8 token và warm-up một lượt mỗi biến thể. Giữ khối cố định ở đầu cho TTFT trung vị thấp hơn khoảng **24 lần** so với B với reuse 0. Khi đưa giờ lên đầu, chỉ 14 token khớp cache. Reuse 256 giữ nguyên số token khớp cache và số token tính lại, đúng với dự đoán.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng ghi trước khi đo là KLD ≤ 0,06, tỷ lệ trùng token đầu ≥ 90%, và mức giảm điểm tiếng Việt ≤ 5 điểm phần trăm so với bản tham chiếu Q8_0.

| Bản | GiB | Prefill 512 (token/s) | Decode 128 (token/s) | Mean KLD | Trùng top-1 | PPL so với BF16 | Tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-1.7B-Q4_K_M.gguf | 1,031 | 3620,9 ± 26,6 | 114,6 ± 0,4 | 0,3624 | 67,94% | 1,0111 | 6/30 | Trượt ngưỡng KLD và top-1 |
| Qwen3-1.7B-Q8_0.gguf | 1,708 | 3568,2 ± 11,9 | 84,7 ± 0,2 | 0,0541 | 87,60% | 1,0183 | 6/30 | Trượt ngưỡng top-1 |
| Qwen3-1.7B-Q8_0-F16-embd.gguf | 1,980 | 3423,0 ± 161,9 | 73,4 ± 2,0 | 0,0405 | 88,68% | 1,0086 | 7/30 | Trượt ngưỡng top-1 |
| Qwen3-1.7B-Q8_0-F16-attn.gguf | 2,288 | 3599,6 ± 19,9 | 64,2 ± 1,6 | 0,0220 | 90,78% | 1,0234 | 7/30 | Qua |

Các bản GGUF được lượng tử hóa từ cùng file BF16. Logits đối chiếu dùng 8 chunk × 512 token với batch 512. Tốc độ là trung bình ± độ lệch chuẩn của 5 lần lặp bằng llama-bench b12977 trên RTX 3050 Ti.
So với Q8_0, Q4_K_M tăng 1,5% ở prefill và tăng 35,4% ở decode.

Q4_K_M và Q8_0 ban đầu đều trượt cửa phân phối. Đối chiếu lại trên CPU cho 67,941% và 87,598% trùng top-1. Tự đối chiếu BF16 trên CPU đạt 100%. Sau đó thử hai biến thể Q8_0 giữ ma trận embedding ở F16, với bản `F16-attn` giữ thêm các ma trận chiếu Q, K, V và đầu ra attention ở F16. Q8_0 chuẩn vẫn là mốc điểm tiếng Việt và cả bốn bản đều đạt cửa tiếng Việt theo mốc này. Ba ngưỡng giữ nguyên trong suốt bài.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Đo `Qwen3-1.7B-Q8_0-F16-attn.gguf` với llama.cpp b12977 bằng tải open-loop Poisson. Dùng 20 request mỗi mức, seed 22, warm-up hai lượt trên các slot, prefix chung và 32 token đầu ra. Context là 4.096 token mỗi slot. Lần đo dùng cho khuyến nghị đặt phần VRAM chừa lại của chế độ tự phân bổ ở 256 MiB qua `LLAMA_ARG_FIT_TARGET`. Các lượt thăm dò với mục tiêu mặc định 1.024 MiB vượt SLO từ mức tải thấp nhất đã thử.

| Rate (req/s) | `-np 1` TTFT p95 (s) | `-np 1` ITL p50 (ms) | `-np 2` TTFT p95 (s) | `-np 2` ITL p50 (ms) |
|---:|---:|---:|---:|---:|
| 0,25 | 2,51 | 27,8 | 1,38 | 36,5 |
| 0,35 | 3,91 | 27,6 | 3,37 | 43,7 |
| 0,50 | 1,70 | 28,4 | 2,15 | 43,5 |
| 0,65 | 1,98 | 29,3 | 2,83 | 58,3 |
| 0,80 | 2,69 | 29,8 | 2,60 | 44,9 |
| 0,95 | 3,03 | 30,4 | 3,10 | 43,6 |
| 1,10 | 4,20 | 30,1 | 3,16 | 44,3 |
| 1,35 | 1,62 | 18,1 | 5,91 | 55,9 |
| 1,60 | 1,82 | 18,1 | 6,03 | 51,2 |

`-np 1` vượt SLO ngay tại 0,25 req/s. Một số mức cao hơn đạt riêng lẻ, nhưng quy tắc dừng ở lần trượt đầu tiên khiến lần đo này chưa xác lập knee cho một slot.

`-np 2` đạt knee 0,25 req/s với TTFT p95 1,38 giây và goodput 0,247 req/s. Cả 20 request ở mức này hoàn tất. Mức tiếp theo 0,35 req/s có TTFT p95 3,37 giây.

Ở cùng 0,65 req/s, ITL p50 là 29,3 ms ở `-np 1` và 58,3 ms ở `-np 2`.

Knee dùng TTFT p95 và độ ổn định của hàng chờ, dừng ở lần trượt đầu tiên. Goodput đếm request đạt cả ngưỡng TTFT và ITL.

![Knee](../results/sweep.svg)

## Giới hạn

Kết quả áp dụng cho Qwen3-1.7B và RTX 3050 Ti trên laptop này với prompt khoảng 3.032 token, phần đầu chung và độ dài output cố định. Với 20 request mỗi mức tải, TTFT p95 là giá trị thứ 19 trong mẫu và thay đổi rõ giữa các mức. Bản được chọn đúng 7/30 câu tiếng Việt. Gate tiếng Việt giới hạn mức giảm tương đối so với Q8_0, vì vậy kết quả này chỉ đủ cho quyết định trong bài lab. Hai cấu hình Q8_0 hỗn hợp được thử sau khi hai bản chuẩn trượt, trên cùng tập đo KLD và tiếng Việt. Chưa kiểm tra trên tập độc lập, ở context dài, hoặc với prefix riêng cho từng request.

## Tái lập trên Windows

Các lệnh chạy từ thư mục gốc repo. Đường dẫn bên dưới dùng bản llama-server đang cài kèm Ollama trên máy đo.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:LLAMA_BIN_DIR = 'E:\Ollama\lib\ollama'
$env:GGML_BACKEND_PATH = Join-Path $env:LLAMA_BIN_DIR 'vulkan\ggml-vulkan.dll'
$env:GGML_VK_VISIBLE_DEVICES = '1'
$model = 'models/Qwen3-1.7B-Ollama-Q4_K_M.gguf'
python steps/1_kv.py --model $model --config data/configs/Qwen3-1.7B.json --cache-types f16 q8_0
python steps/2_prompt_order.py --model $model --turns 20 --variants A:0 B:0 B:256
```

Bước 3 dùng bộ công cụ llama.cpp b12977 Windows Vulkan đã giải nén ở `models/.runtime/b12977-vulkan-verified`. Các bản quant được tạo từ cùng file BF16. Logits tham chiếu được tính trên CPU và các bản quant được benchmark trên GPU. [Bản phát hành llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) · [Trọng số BF16 và checksum](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/blob/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-BF16.gguf)

Tệp BF16 hoàn chỉnh được tải theo từng đoạn, sau đó kiểm SHA-256 với bản phát hành đã ghim. Các lệnh dưới đây dùng tệp đã xác minh trong `models/` và starter của repo. Bản starter dùng để đo đặt `-b 512` cho cả bước tạo logits và bước đối chiếu, nhằm xử lý sai lệch phát hiện với batch mặc định trên bản Windows b12977.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:LLAMA_BIN_DIR = (Resolve-Path 'models/.runtime/b12977-vulkan-verified').Path
Remove-Item Env:GGML_BACKEND_PATH -ErrorAction SilentlyContinue
$env:GGML_VK_VISIBLE_DEVICES = '1'
$bf16 = 'models/Qwen3-1.7B-BF16.gguf'
if ((Get-FileHash -LiteralPath $bf16).Hash -ne '3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9') { throw 'Sai SHA-256 của BF16' }
$q4 = 'models/Qwen3-1.7B-Q4_K_M.gguf'
$q8 = 'models/Qwen3-1.7B-Q8_0.gguf'
$q8Embd = 'models/Qwen3-1.7B-Q8_0-F16-embd.gguf'
$q8Attn = 'models/Qwen3-1.7B-Q8_0-F16-attn.gguf'
$kld = 'models/Qwen3-1.7B-base.kld'
$quantize = Join-Path $env:LLAMA_BIN_DIR 'llama-quantize.exe'
& $quantize $bf16 $q4 Q4_K_M
& $quantize $bf16 $q8 Q8_0
& $quantize --token-embedding-type f16 --output-tensor-type f16 $bf16 $q8Embd Q8_0
$attnF16 = @('--tensor-type', 'attn_q\.weight=f16',
             '--tensor-type', 'attn_k\.weight=f16',
             '--tensor-type', 'attn_v\.weight=f16',
             '--tensor-type', 'attn_output\.weight=f16')
& $quantize --token-embedding-type f16 --output-tensor-type f16 @attnF16 $bf16 $q8Attn Q8_0
& (Join-Path $env:LLAMA_BIN_DIR 'llama-perplexity.exe') -m $bf16 -ngl 0 -f data/logix/kld_text.txt -c 512 -b 512 --chunks 8 --kl-divergence-base $kld
python steps/3_quant.py --models $q4 $q8 $q8Embd $q8Attn --reference Qwen3-1.7B-Q8_0.gguf --kld-base $kld --ctx 512 --chunks 8 --repeats 5
```

Để lặp lại phép đo tải dùng cho khuyến nghị, giữ thiết lập Windows Vulkan b12977 ở trên và chạy lệnh sau.

```powershell
$env:LLAMA_ARG_FIT_TARGET = '256'
python steps/4_sweep.py --model models/Qwen3-1.7B-Q8_0-F16-attn.gguf --np 1 2 --rates 0.25 0.35 0.5 0.65 0.8 0.95 1.1 1.35 1.6 --n 20 --slo-ttft 2 --slo-itl 0.1 --stop-factor 6
Remove-Item Env:LLAMA_ARG_FIT_TARGET
python verify.py
```
