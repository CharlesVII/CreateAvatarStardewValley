# ComfyUI MCP Server (`comfyui-mcp`)

MCP Server thuần Python chuẩn (không cần cài thêm thư viện ngoài, giao tiếp JSON-RPC 2.0 qua `stdio`), giúp **Antigravity điều khiển trực tiếp ComfyUI đang chạy local trên GPU máy bạn** tại `http://127.0.0.1:8188`.

---

## 1. Công dụng chính của `comfyui-mcp`

- **Sinh ảnh local hoàn toàn trên GPU của bạn**: Không bị giới hạn hay chặn bởi bộ lọc nội dung cloud (ví dụ trang phục bikini `Beach`), không gặp lỗi quá tải `HTTP 503`, không tốn credit bên ngoài.
- **Tự động hóa khép kín quy trình làm portrait/spritesheet**: Antigravity có thể tự gửi prompt hoặc workflow → chờ GPU vẽ xong → tải ảnh PNG về thư mục dự án → tự cắt nền trong suốt `512×512` và ghép lưới `2×2` hoặc spritesheet biểu cảm.
- **Dùng chung ở mọi phiên Antigravity**: Đã được đăng ký toàn cục (global) trong `C:\Users\Nhan\.gemini\config\mcp_config.json`, chỉ cần bật ComfyUI là dùng được ở bất kỳ workspace nào.
- **Hỗ trợ dựng graph nâng cao bằng Python & chạy workflow JSON**: Đã tích hợp sẵn trình dựng graph Bước 1 (`workflow_step1_hires.py`) và chạy được mọi API workflow JSON nâng cao qua `comfyui_run_workflow`.

---

## 2. Biến môi trường cấu hình

- `COMFYUI_URL`: Địa chỉ API của ComfyUI (mặc định: `http://127.0.0.1:8188`).
- `COMFYUI_ROOT`: Thư mục cài đặt bản ComfyUI Portable (mặc định: `D:\ComfyUI\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable`).

---

## 3. Đồ thị nâng cấp Bước 1 (`workflow_step1_hires.py`)

File `workflow_step1_hires.py` dựng sẵn đồ thị **Hires.fix 2 bước + Clip Skip `-2`** tối ưu cho model chân dung SD 1.5 (như `majicmix7.safetensors`) trên RTX 3050 (6 GB VRAM), và có sẵn cổng chờ cho `LoRA`, `VAE`, `UpscaleModel`:

1. `CheckpointLoaderSimple` → nạp model gốc (`majicmix7.safetensors`).
2. *(Tùy chọn)* `LoraLoader` → gắn thêm LoRA khi bạn bổ sung vào `models/loras`.
3. *(Tùy chọn)* `VAELoader` → thay VAE rời khi có file trong `models/vae`.
4. `CLIPSetLastLayer (stop_at_clip_layer = -2)` → Clip Skip `-2` giúp gương mặt và bám prompt tự nhiên hơn.
5. `CLIPTextEncode` (Positive / Negative) + `EmptyLatentImage (512×512)`.
6. **Pass 1 (`KSampler`, `dpmpp_2m` + `karras`, 25 steps, `denoise=1.0`) → `VAEDecode`** → tạo bố cục & tỷ lệ cơ thể chuẩn ở `512×512`.
7. **Pass 2 Hires.fix**: `ImageScaleBy (lanczos ×2.0)` *(hoặc `UpscaleModelLoader -> ImageUpscaleWithModel -> ImageScale` nếu truyền `upscale_model`)* → `VAEEncode` → **`KSampler` (`dpmpp_2m` + `karras`, 15 steps, `denoise=0.40`)** → `VAEDecode` → `SaveImage` ra ảnh **`1024×1024`** sắc nét.

Xuất file API JSON mẫu (`workflows/04_SD15_MajicMix_HiresFix_2Buoc_API.json`):

```powershell
python "d:\ChaRLEsVI\Generate Art StadrewValley\tools\comfyui_mcp\workflow_step1_hires.py"
```

---

## 4. Các chức năng (6 MCP Tools)

1. **`comfyui_status`** — *Kiểm tra trạng thái hệ thống*
   - Kiểm tra xem ComfyUI có đang bật không, trả về phiên bản ComfyUI, tên GPU, lượng VRAM tổng/còn trống, và số tác vụ đang chạy/chờ trong hàng đợi (`/system_stats`, `/queue`).

2. **`comfyui_list_models`** — *Liệt kê model & bộ lấy mẫu đang cài*
   - Quét trực tiếp các model mà ComfyUI đang nhận diện: **Checkpoints**, **LoRAs**, **VAEs**, **ControlNets**, **Upscale Models**, danh sách **Samplers** và **Schedulers**.

3. **`comfyui_upload_image`** — *Tải ảnh từ máy lên thư mục `input` của ComfyUI*
   - Tham số: `image_path` (bắt buộc), `subfolder` (tùy chọn), `overwrite` (mặc định `true`).
   - Dùng để đưa ảnh tham chiếu (như mặt Abigail hoặc khung pose) vào ComfyUI phục vụ `img2img`, ControlNet hoặc IP-Adapter.

4. **`comfyui_generate_txt2img`** — *Tạo ảnh từ văn bản theo pipeline Bước 1 (`Hires.fix 2 bước`)*
   - Sử dụng trực tiếp `build_step1_hires_graph`: mặc định `sampler_name="dpmpp_2m"`, `scheduler="karras"`, `clip_skip=-2`, `hires_fix=True` (`scale=2.0`, `hires_steps=15`, `hires_denoise=0.40`), hỗ trợ tùy chọn `vae`, `lora`, `upscale_model`.
   - Tự động lưu ảnh tải về vào `save_to_path` / `save_dir` (mặc định `d:\ChaRLEsVI\Generate Art StadrewValley\Output\ComfyUI`).

5. **`comfyui_generate_img2img`** — *Biến đổi từ ảnh gốc (`Image-to-Image`)*
   - Tự động upload `input_image_path` lên ComfyUI, mã hóa qua `VAEEncode` rồi chạy `KSampler` theo mức `denoise` (`0.0` giữ nguyên ảnh gốc – `1.0` vẽ lại hoàn toàn, mặc định `0.65`) và tải ảnh kết quả về.

6. **`comfyui_run_workflow`** — *Chạy workflow JSON tùy biến nâng cao*
   - Nhận trực tiếp một object JSON hoặc đường dẫn file `.json` (như `workflows/04_SD15_MajicMix_HiresFix_2Buoc_API.json` hoặc file xuất bằng **Save (API Format)** trong ComfyUI), gửi lên `/prompt`, theo dõi tới khi xong và tải toàn bộ ảnh đầu ra về `save_dir`.
   - Xem thêm danh sách đầy đủ các workflow kéo-thả, model/LoRA cần tải và bảng `sampler_name + scheduler` trong `workflows/HUONG_DAN_WORKFLOW_VA_MODEL.md`.

---

## 5. Chế độ dòng lệnh (`--cli`)

```powershell
python "d:\ChaRLEsVI\Generate Art StadrewValley\tools\comfyui_mcp\server.py" --cli status
python "d:\ChaRLEsVI\Generate Art StadrewValley\tools\comfyui_mcp\server.py" --cli list-models
```

---

## 6. Kích hoạt & làm mới trong Antigravity

- Cấu hình đã được lưu tại: `C:\Users\Nhan\.gemini\config\mcp_config.json` dưới tên **`comfyui-mcp`**.
- Trước khi dùng, hãy đảm bảo bạn đã chạy ComfyUI (`http://127.0.0.1:8188`).
- Trong giao diện Antigravity, mở **Additional Options (`...`) > MCP Servers** rồi bấm làm mới/kết nối lại **`comfyui-mcp`** sau khi cập nhật `server.py` để Antigravity nạp bộ tham số mới của `comfyui_generate_txt2img`.
