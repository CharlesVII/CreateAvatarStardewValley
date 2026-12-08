# Hướng dẫn Workflow, Model/LoRA & Bảng `sampler_name + scheduler`

Tài liệu này tổng hợp toàn bộ workflow trong thư mục `workflows\` cùng danh sách đầy đủ Model, Text Encoder, VAE, LoRA và thông số sampler chuẩn để bạn dễ mang về nhà cài lại nếu thiếu file.

---

## 1. Ý nghĩa từng file Workflow trong thư mục này

| Tên file | Loại file | Dùng cho model | Công dụng |
| :--- | :--- | :--- | :--- |
| `01_Krea2_Tao_Anh_Goc_Co_Nut_LoRA.json` | Kéo-thả trực tiếp vào ComfyUI (UI) | **Krea-2 Photographic Turbo** | Tạo ảnh gốc nhân vật (tỉ lệ `896×1152`), có sẵn nút gạt **`Bật LoRA? (true/false)`** để so sánh trước/sau LoRA trên cùng 1 seed. |
| `02_Krea2_Sua_Bieu_Cam_Mat_Inpaint.json` | Kéo-thả trực tiếp vào ComfyUI (UI) | **Krea-2 Photographic Turbo** | Sửa biểu cảm khuôn mặt (10 ô spritesheet) từ ảnh gốc Krea-2; tự làm mềm viền mask và **khóa 100% pixel cơ thể, trang phục/bikini, tóc**. |
| `03_WAI_Sua_Bieu_Cam_Mat_Inpaint.json` | Kéo-thả trực tiếp vào ComfyUI (UI) | **WAI Illustrious XL** | Sửa biểu cảm khuôn mặt từ ảnh gốc WAI (`WAI-SemiRealAnime-IL-v1` hoặc `WAI-LuminousArt-IL-v1`), có sẵn `Clip Skip = -2`, Negative Prompt và khóa pixel thân người. |
| `04_SD15_MajicMix_HiresFix_2Buoc_API.json` | API JSON (chạy qua MCP / code) | **SD 1.5 (`majicmix7`)** | Workflow chạy ngầm qua `comfyui-mcp` (`comfyui_run_workflow`), vẽ `512×512` rồi Hires.fix lên `1024×1024`. |
| `05_Flux2_Klein9B_Doi_Pose_Va_Bieu_Cam.json` | Kéo-thả trực tiếp vào ComfyUI (UI) | **FLUX.2 Klein 9B Base** | Đổi cả **Pose + Biểu cảm** mà vẫn giữ nguyên mặt, tóc, phụ kiện và trang phục từ Ảnh 1; có nút gạt 1-click dùng thêm **Ảnh 2 làm dáng Pose/Depth mẫu**. |
| `06_WAI_Doi_Pose_Va_Bieu_Cam_2Tang.json` | Kéo-thả trực tiếp vào ComfyUI (UI) | **FLUX.2 Klein 9B Base + WAI Illustrious XL** | Đổi cả **Pose + Biểu cảm** cho ảnh gốc **WAI** mà vẫn khóa nguyên phụ kiện/trang phục/khuôn mặt ở Tầng 1, rồi tự động tô lại 100% nét vẽ WAI ở Tầng 2 (`denoise = 0.32`). |

*(Ghi chú: 5 file `01_`, `02_`, `03_`, `05_`, `06_` bạn chỉ cần **kéo thả trực tiếp vào trình duyệt ComfyUI** là hiện đủ node; riêng file `04_` là API format cho MCP.)*

---

## 2. Danh sách Model & LoRA cần có (để tải lại khi về nhà)

Chép đúng vào từng thư mục con tương ứng trong `ComfyUI\models\`, sau đó quay lại trình duyệt ComfyUI bấm phím **`R`** (Refresh) để nhận model:

### A. Bộ **Krea-2 Photographic Turbo** *(cần cho `01_` và `02_`)*

| Thành phần | Tên file chính xác | Dung lượng | Thư mục lưu trong ComfyUI | Nguồn tải |
| :--- | :--- | :---: | :--- | :--- |
| **Diffusion Model (UNET)** | `krea2_photographic_turbo_fp8_scaled.safetensors` | ~12.5 GB | `ComfyUI\models\diffusion_models\` | Tìm **`Krea-2 Photographic Turbo fp8`** (Civitai) hoặc bản gốc tại [Comfy-Org/Krea-2 (diffusion_models)](https://huggingface.co/Comfy-Org/Krea-2/tree/main/diffusion_models) |
| **Text Encoder (CLIP)** | `qwen3vl_4b_fp8_scaled.safetensors` *(đủ chuẩn là `5,242,467,968` bytes)* | ~5.0 GB | `ComfyUI\models\text_encoders\` | [Comfy-Org/Krea-2 (text_encoders)](https://huggingface.co/Comfy-Org/Krea-2/tree/main/text_encoders) |
| **VAE** | `qwen_image_vae.safetensors` | ~242 MB | `ComfyUI\models\vae\` | [Comfy-Org/Krea-2 (vae)](https://huggingface.co/Comfy-Org/Krea-2/tree/main/vae) |
| **LoRA khuôn mặt châu Á** *(tùy chọn, rất hợp)* | `hina_Krea2Turbo_asianMix_v6.0-R4.safetensors` | ~224 MB | `ComfyUI\models\loras\` | [[Krea2 Turbo] Asian Mix Lora - Civitai](https://civitai.red/models/2746042/krea2-turbo-asian-mix-lora) *(Trigger: `asian woman`, strength: `0.6 – 0.8`)* |

> **Mẹo tải file lớn không bị lỗi đứt mạng (corrupt/incomplete):**
> Nếu tải `qwen3vl_4b_fp8_scaled.safetensors` (hoặc file > 4 GB) qua trình duyệt bị thiếu vài MB cuối khiến ComfyUI báo `extends past the end of the file`, hãy mở PowerShell chạy `curl.exe -C - -L` để tải nối tiếp phần còn thiếu:
> ```powershell
> curl.exe -C - -L "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors" -o "D:\ComfyUI\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\ComfyUI\models\text_encoders\qwen3vl_4b_fp8_scaled.safetensors"
> ```

### B. Bộ **WAI Illustrious XL** *(cần cho `03_` và Tầng 2 của `06_`)*

| Thành phần | Tên file chính xác | Dung lượng | Thư mục lưu trong ComfyUI | Nguồn tải |
| :--- | :--- | :---: | :--- | :--- |
| **Checkpoint bán thực tế** *(khuyên dùng)* | `WAI-SemiRealAnime-IL-v1.safetensors` | ~6.6 GB | `ComfyUI\models\checkpoints\` | Civitai (tìm `WAI-SemiRealAnime-IL`) |
| **Checkpoint anime/nghệ thuật** | `WAI-LuminousArt-IL-v1.safetensors` | ~6.6 GB | `ComfyUI\models\checkpoints\` | Civitai (tìm `WAI-LuminousArt-IL`) |

### C. Bộ **SD 1.5** *(cần cho `04_` và MCP mặc định)*

| Thành phần | Tên file chính xác | Dung lượng | Thư mục lưu trong ComfyUI | Nguồn tải |
| :--- | :--- | :---: | :--- | :--- |
| **Checkpoint người thật châu Á** | `majicmix7.safetensors` | ~2.0 GB | `ComfyUI\models\checkpoints\` | Civitai (tìm `majicMIX realistic v7`) |
| **Checkpoint anime** | `AstrAnime_V6.safetensors` | ~2.0 GB | `ComfyUI\models\checkpoints\` | Civitai (tìm `AstrAnime V6`) |

### D. Bộ **FLUX.2 Klein 9B Base** *(cần cho `05_` và Tầng 1 của `06_` — không cần tải thêm file mới ngoài 3 file này + checkpoint WAI sẵn có)*

| Thành phần | Tên file chính xác | Dung lượng | Thư mục lưu trong ComfyUI | Nguồn tải |
| :--- | :--- | :---: | :--- | :--- |
| **Diffusion Model (UNET)** | `flux-2-klein-base-9b-fp8.safetensors` | ~9.5 GB | `ComfyUI\models\diffusion_models\` | [black-forest-labs/FLUX.2-klein-base-9b-fp8](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8) *(Repo yêu cầu đăng nhập Hugging Face bấm **Agree and access repository** 1 lần trước khi tải)* |
| **Text Encoder (CLIP)** | `qwen_3_8b_fp8mixed.safetensors` *(đặt `type = flux2`)* | ~8.07 GB | `ComfyUI\models\text_encoders\` | [Comfy-Org/flux2-klein-9B (qwen_3_8b_fp8mixed.safetensors)](https://huggingface.co/Comfy-Org/flux2-klein-9B/resolve/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors) |
| **VAE** | `full_encoder_small_decoder.safetensors` | ~238 MB | `ComfyUI\models\vae\` | [black-forest-labs/FLUX.2-small-decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/resolve/main/full_encoder_small_decoder.safetensors) |

> **Lệnh tải nhanh bằng PowerShell (`curl.exe -C - -L`, tự nối tiếp nếu đứt mạng):**
> 1. Hai file public tải ngay được không cần đăng nhập:
> ```powershell
> curl.exe -C - -L "https://huggingface.co/Comfy-Org/flux2-klein-9B/resolve/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors" -o "D:\ComfyUI\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\ComfyUI\models\text_encoders\qwen_3_8b_fp8mixed.safetensors"
> curl.exe -C - -L "https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/resolve/main/full_encoder_small_decoder.safetensors" -o "D:\ComfyUI\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\ComfyUI\models\vae\full_encoder_small_decoder.safetensors"
> ```
> 2. Với `flux-2-klein-base-9b-fp8.safetensors` (~9.5 GB): vào link repo trên bấm **Agree and access repository** rồi tải qua trình duyệt (hoặc chạy `curl.exe -C - -L -H "Authorization: Bearer hf_TOKEN_CUA_BAN" "https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8/resolve/main/flux-2-klein-base-9b-fp8.safetensors" -o "D:\ComfyUI\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\ComfyUI\models\diffusion_models\flux-2-klein-base-9b-fp8.safetensors"`).

---

## 3. Bảng ghi chú cặp `sampler_name + scheduler` & thông số `KSampler`

### A. Hệ **Krea-2 Photographic Turbo** (`CFG = 1.0`, không dùng `CLIPSetLastLayer`)

| `sampler_name` | `scheduler` | `Steps` | Đặc điểm ảnh đầu ra |
| :--- | :--- | :---: | :--- |
| **`res_multistep`** | **`simple`** *(hoặc `beta`)* | `8` | **Khuyên dùng nhất**: giữ chi tiết mắt, tóc và vải sắc nét hơn `euler`, ít bị mịn giả ở 8 steps. |
| **`euler`** | **`simple`** | `8` | Cấu hình mặc định gốc của Krea-2 Turbo, tốc độ nhanh và ổn định. |
| **`er_sde`** | **`simple`** *(hoặc `beta`)* | `8 – 10` | Tạo kết cấu da và ánh sáng có độ hạt nhẹ giống ảnh chụp máy ảnh DSLR thật. |
| **`dpmpp_2m`** | **`beta`** *(hoặc `sgm_uniform`)* | `8 – 10` | Độ tương phản rõ, viền tóc và đường nét gọn gàng trên nền trắng studio. |

> **Lưu ý cho Krea-2 Turbo:**
> - Giữ **`CFG = 1.0`** *(dùng `ConditioningZeroOut` làm Negative)*.
> - **Tránh** chọn `heun`, `dpm_2`, `dpmpp_2s_ancestral` (chậm gấp đôi trên RTX 3050 và dễ nhiễu ở 8 steps).
> - Khi dùng **`02_Krea2_Sua_Bieu_Cam_Mat_Inpaint.json`**: giữ `denoise = 0.45 – 0.65` và **bật `Bật LoRA? = true`** nếu ảnh gốc có dùng Asian Mix LoRA.

---

### B. Hệ **WAI Illustrious XL** (`Clip Skip = -2`, `CFG = 5.5 – 6.5`)

| `sampler_name` | `scheduler` | `Steps` | Đặc điểm ảnh đầu ra |
| :--- | :--- | :---: | :--- |
| **`euler_ancestral`** | **`normal`** | `24 – 28` | **Chuẩn nhất cho WAI / Illustrious XL**: ánh sáng mềm, da tự nhiên, biểu cảm sinh động. |
| **`dpmpp_2m`** | **`karras`** | `24 – 28` | Nét đậm và sắc hơn đôi chút, tương phản cao; giữ `CFG = 5.5 – 6.0`. |

> **Cảnh báo thông số WAI:** Tuyệt đối **không** để `CFG = 1.0 – 2.0` hay `sgm_uniform` của Krea-2 cho WAI (ảnh sẽ bị bệt, nhạt màu và không bám prompt).

---

### C. Hệ **SD 1.5 (`majicmix7` / `AstrAnime_V6`)** (`Clip Skip = -2`, `CFG = 7.0`)

| `sampler_name` | `scheduler` | `Steps` | Đặc điểm ảnh đầu ra |
| :--- | :--- | :---: | :--- |
| **`dpmpp_2m`** | **`karras`** | `25` (Pass 1) / `15` (Pass 2 Hires.fix) | Sắc nét, ổn định, ít lỗi giải phẫu; Pass 2 Hires.fix đặt `denoise = 0.38 – 0.42`. |
| **`dpmpp_2m_sde`** | **`karras`** | `25 – 30` | Mịn da và ánh sáng chân thực, hợp chụp chân dung `majicmix7`. |

---

### D. Hệ **FLUX.2 Klein 9B Base** *(Full Steps — ưu tiên chất lượng tối đa)*

Workflow `05_` tách scheduler qua node **`Flux2Scheduler`** + chọn sampler qua **`KSamplerSelect`** (nối vào `SamplerCustomAdvanced`):

| `sampler_name` (`KSamplerSelect`) | Scheduler (`Flux2Scheduler`) | `Steps` | `CFG` (`CFGGuider`) | Đặc điểm ảnh đầu ra |
| :--- | :--- | :---: | :---: | :--- |
| **`euler`** | `Flux2Scheduler` | `24 – 28` | `4.5` *(4.0–5.0)* | **Mặc định ổn định nhất**: giữ rất chuẩn khuôn mặt, phụ kiện và tư thế mới theo `ReferenceLatent`. |
| **`res_multistep`** | `Flux2Scheduler` | `24 – 28` | `4.5` *(4.0–5.0)* | Nét chi tiết vải denim, tóc và mắt sắc sảo hơn một chút. |
| **`er_sde`** | `Flux2Scheduler` | `24 – 28` | `4.0 – 4.5` | Kết cấu da và ánh sáng studio chân thực tự nhiên. |

> **Lưu ý quan trọng cho FLUX.2 Klein 9B Base:**
> - **Tuyệt đối không** nhầm sang thông số của bản **Distilled** (`4 steps, CFG = 1.0`): bản **Base** cần **`24 – 28 steps`** và **`CFG = 4.0 – 5.0`** mới nét và bám lệnh đổi pose chuẩn.
> - **Negative Prompt** để trống `""` theo đúng chuẩn của Base Edit.

---

## 4. Mức `denoise` nhanh khi sửa biểu cảm (`02_` và `03_`)

- **`0.45 – 0.50`**: Biểu cảm nhẹ *(Calm, Gentle Smile, Worried, Annoyed)* — giữ gần như nguyên nét mặt gốc.
- **`0.55`**: Biểu cảm rõ *(Happy cười tươi, Sad rớm lệ)*.
- **`0.60 – 0.65`**: Biểu cảm mạnh *(Blushing đỏ mặt, Surprised ngạc nhiên, Pouting phồng má giận)* — không nên vượt `0.70` để tránh đổi mặt nhân vật.
- **Tầng 2 của `06_` (WAI Refine sau khi đổi Pose)**: `0.25 – 0.28` bám cực sát chi tiết nhỏ từ Tầng 1; **`0.32` là mức cân bằng chuẩn**; `0.35 – 0.38` nét vẽ WAI/2D đậm rõ hơn *(tránh `> 0.42` để không bị xê dịch tay hoặc mặt)*.
