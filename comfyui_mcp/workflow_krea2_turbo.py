#!/usr/bin/env python3
"""Trình xuất Workflow UI kéo-thả cho ComfyUI dành riêng cho Krea-2 Photographic Turbo.

Mở gói từ template chính thức của ComfyUI 0.47.0 (`image_krea2_turbo_t2i.json`) thành
sơ đồ 13 node rõ ràng từ trái sang phải, có sẵn nút gạt Bật/Tắt LoRA (`PrimitiveBoolean`
+ `ComfySwitchNode` + `LoraLoaderModelOnly`) để bạn tự kéo thả file `.json` vào
ComfyUI và so sánh trực tiếp trước/sau khi bật LoRA.
"""

import argparse
import json
from pathlib import Path
import uuid

LORAS_DIR = Path(r"D:\ComfyUI\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\ComfyUI\models\loras")

DEFAULT_KREA2_POSITIVE = (
    "Photorealistic Korean fashion studio photography of an asian woman, a charming young "
    "Korean woman in her mid-20s with fair luminous porcelain skin, soft rosy blush, bright "
    "vivid emerald-green eyes, and long wavy lilac-violet hair styled half-up with a muted "
    "teal satin ribbon bow clipped on the side. She wears a slim black velvet choker with a "
    "small silver-mounted purple amethyst pendant, an open sleeveless dark indigo washed "
    "denim vest over a fitted charcoal ribbed crop tank top showing a hint of waist, and "
    "high-waisted fitted olive-charcoal cargo pants with a dark leather belt and delicate "
    "silver waist chain. Three-quarter vertical studio lookbook shot framed cleanly from "
    "slightly above her head down to her knees, natural realistic hourglass proportions and "
    "slender waist. Relaxed candid standing pose with gentle weight shift, one hand casually "
    "lifting a wavy lilac hair strand near her collarbone and the other thumb hooked lightly "
    "in her front pocket, warm engaging smile looking directly at the camera. Soft diffused "
    "commercial studio lighting, crisp 85mm DSLR focus, natural skin texture, pure seamless "
    "solid white background, zero cast shadow, absolutely no text, no watermark, no logos."
)

NOTE_VI = """## Hướng dẫn nhanh Krea-2 Turbo + Nút gạt LoRA

1. **Cách dùng nút gạt `Bật LoRA? (Enable LoRA)`**:
   - **`false` (Tắt)**: Model đi thẳng `UNETLoader -> KSampler` (bỏ qua LoRA hoàn toàn).
   - **`true` (Bật)**: Model đi qua `UNETLoader -> LoraLoaderModelOnly (0.70) -> KSampler`.
2. **Gắn file `[Krea2 Turbo] Asian Mix Lora`**:
   - Chép file `.safetensors` vào `ComfyUI/models/loras/` rồi bấm phím **R** trên ComfyUI.
   - Chọn đúng tên file trong node `LoraLoaderModelOnly`, sau đó gạt `Bật LoRA?` sang `true`.
   - Khuyến nghị `strength_model = 0.6 - 0.8` (trigger `asian woman` đã có sẵn trong prompt).
3. **Mẹo so sánh trước/sau LoRA trên cùng 1 ảnh**:
   - Đổi `control after generate` trong `KSampler` từ `randomize` sang **`fixed`**.
   - Chạy 1 lần khi `Bật LoRA? = false`, rồi gạt sang `true` chạy lại đúng seed đó để thấy ngay sự khác biệt.
4. **Thông số Turbo & Cặp `sampler_name + scheduler` gợi ý**:
   - `CLIPLoader`: giữ nguyên `type = krea2` (`qwen3vl_4b_fp8_scaled.safetensors`).
   - `KSampler`: `Steps = 8` (`8-10`), `CFG = 1.0`, `denoise = 1.00`.
   - `res_multistep` + `simple`: **Khuyên dùng** — mắt, tóc, chi tiết sắc nét hơn `euler` ở 8 steps.
   - `euler` + `simple`: Mặc định gốc của Krea-2 Turbo, chạy nhanh và ổn định.
   - `er_sde` + `simple`: Kết cấu da và vải có độ hạt tự nhiên kiểu ảnh chụp DSLR.
   - `dpmpp_2m` + `beta`: Tương phản rõ, viền tóc gọn (`8-10` steps).
   - Tránh `heun`, `dpm_2`, `dpmpp_2s_ancestral` (chậm gấp đôi, dễ nhiễu ở 8 steps).
   - Nếu `896x1152` chạy hơi lâu trên RTX 3050 (6 GB VRAM), hạ `EmptyLatentImage` xuống `768x1024`.
"""


def _detect_default_lora() -> str:
    if LORAS_DIR.is_dir():
        candidates = sorted(p.name for p in LORAS_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors")
        if candidates:
            return candidates[0]
    return "AsianMix_Krea2_Turbo_v6.safetensors"


def build_krea2_turbo_ui_workflow(
    positive: str = DEFAULT_KREA2_POSITIVE,
    unet_name: str = "krea2_photographic_turbo_fp8_scaled.safetensors",
    clip_name: str = "qwen3vl_4b_fp8_scaled.safetensors",
    vae_name: str = "qwen_image_vae.safetensors",
    lora_name: str | None = None,
    lora_strength: float = 0.7,
    enable_lora: bool = False,
    width: int = 896,
    height: int = 1152,
    seed: int = 42,
    steps: int = 8,
    cfg: float = 1.0,
    sampler_name: str = "res_multistep",
    scheduler: str = "simple",
    filename_prefix: str = "Krea2_Abigail",
) -> dict:
    """Dựng ComfyUI UI Workflow JSON chuẩn kéo-thả cho Krea-2 Turbo kèm nút gạt Bật/Tắt LoRA."""
    resolved_lora = lora_name.strip() if (lora_name and lora_name.strip()) else _detect_default_lora()
    lora_flag = bool(enable_lora)

    nodes = [
        # Cột 1 (x = 40): Bộ nạp Model, LoRA + Toggle, CLIP, VAE và kích thước Latent
        {
            "id": 1,
            "type": "UNETLoader",
            "pos": [40, 40],
            "size": [380, 90],
            "flags": {},
            "order": 0,
            "mode": 0,
            "inputs": [],
            "outputs": [{"name": "MODEL", "type": "MODEL", "slot_index": 0, "links": [1, 10]}],
            "properties": {"Node name for S&R": "UNETLoader"},
            "widgets_values": [unet_name, "default"],
        },
        {
            "id": 11,
            "type": "LoraLoaderModelOnly",
            "pos": [40, 175],
            "size": [380, 110],
            "flags": {},
            "order": 1,
            "mode": 0,
            "inputs": [{"name": "model", "type": "MODEL", "link": 10}],
            "outputs": [{"name": "MODEL", "type": "MODEL", "slot_index": 0, "links": [11]}],
            "title": "LoRA (Krea-2 Only)",
            "properties": {"Node name for S&R": "LoraLoaderModelOnly"},
            "widgets_values": [resolved_lora, float(lora_strength)],
        },
        {
            "id": 12,
            "type": "PrimitiveBoolean",
            "pos": [40, 325],
            "size": [380, 90],
            "flags": {},
            "order": 2,
            "mode": 0,
            "inputs": [],
            "outputs": [{"name": "BOOLEAN", "type": "BOOLEAN", "slot_index": 0, "links": [12]}],
            "title": "Bật LoRA? (Enable LoRA)",
            "properties": {"Node name for S&R": "PrimitiveBoolean"},
            "widgets_values": [lora_flag],
            "color": "#2a363b",
            "bgcolor": "#3b4d54",
        },
        {
            "id": 2,
            "type": "CLIPLoader",
            "pos": [40, 465],
            "size": [380, 110],
            "flags": {},
            "order": 3,
            "mode": 0,
            "inputs": [],
            "outputs": [{"name": "CLIP", "type": "CLIP", "slot_index": 0, "links": [2]}],
            "properties": {"Node name for S&R": "CLIPLoader"},
            "widgets_values": [clip_name, "krea2", "default"],
        },
        {
            "id": 3,
            "type": "VAELoader",
            "pos": [40, 625],
            "size": [380, 70],
            "flags": {},
            "order": 4,
            "mode": 0,
            "inputs": [],
            "outputs": [{"name": "VAE", "type": "VAE", "slot_index": 0, "links": [3]}],
            "properties": {"Node name for S&R": "VAELoader"},
            "widgets_values": [vae_name],
        },
        {
            "id": 6,
            "type": "EmptyLatentImage",
            "pos": [40, 745],
            "size": [380, 110],
            "flags": {},
            "order": 5,
            "mode": 0,
            "inputs": [],
            "outputs": [{"name": "LATENT", "type": "LATENT", "slot_index": 0, "links": [7]}],
            "properties": {"Node name for S&R": "EmptyLatentImage"},
            "widgets_values": [int(width), int(height), 1],
        },
        # Cột 2 (x = 470): Switch chọn Model gốc hay Model đã gắn LoRA + Positive Prompt + ZeroOut + Ghi chú
        {
            "id": 13,
            "type": "ComfySwitchNode",
            "pos": [470, 40],
            "size": [430, 120],
            "flags": {},
            "order": 6,
            "mode": 0,
            "inputs": [
                {"name": "on_false", "type": "MODEL", "link": 1},
                {"name": "on_true", "type": "MODEL", "link": 11},
                {"name": "switch", "type": "BOOLEAN", "widget": {"name": "switch"}, "link": 12},
            ],
            "outputs": [{"name": "output", "type": "MODEL", "slot_index": 0, "links": [13]}],
            "title": "Switch Model (Tắt / Bật LoRA)",
            "properties": {"Node name for S&R": "ComfySwitchNode"},
            "widgets_values": [lora_flag],
        },
        {
            "id": 4,
            "type": "CLIPTextEncode",
            "pos": [470, 220],
            "size": [430, 250],
            "flags": {},
            "order": 7,
            "mode": 0,
            "inputs": [{"name": "clip", "type": "CLIP", "link": 2}],
            "outputs": [
                {"name": "CONDITIONING", "type": "CONDITIONING", "slot_index": 0, "links": [4, 5]}
            ],
            "title": "Positive Prompt (Abigail)",
            "properties": {"Node name for S&R": "CLIPTextEncode"},
            "widgets_values": [positive],
            "color": "#232",
            "bgcolor": "#353",
        },
        {
            "id": 5,
            "type": "ConditioningZeroOut",
            "pos": [470, 520],
            "size": [320, 60],
            "flags": {},
            "order": 8,
            "mode": 0,
            "inputs": [{"name": "conditioning", "type": "CONDITIONING", "link": 5}],
            "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "slot_index": 0, "links": [6]}],
            "title": "Negative (ZeroOut cho CFG=1)",
            "properties": {"Node name for S&R": "ConditioningZeroOut"},
            "widgets_values": [],
        },
        {
            "id": 10,
            "type": "MarkdownNote",
            "pos": [470, 620],
            "size": [430, 340],
            "flags": {},
            "order": 9,
            "mode": 0,
            "inputs": [],
            "outputs": [],
            "title": "Ghi chú Krea-2 Turbo & Toggle LoRA",
            "properties": {},
            "widgets_values": [NOTE_VI],
            "color": "#222",
            "bgcolor": "#000",
        },
        # Cột 3 (x = 960): KSampler cấu hình Turbo
        {
            "id": 7,
            "type": "KSampler",
            "pos": [960, 40],
            "size": [320, 290],
            "flags": {},
            "order": 10,
            "mode": 0,
            "inputs": [
                {"name": "model", "type": "MODEL", "link": 13},
                {"name": "positive", "type": "CONDITIONING", "link": 4},
                {"name": "negative", "type": "CONDITIONING", "link": 6},
                {"name": "latent_image", "type": "LATENT", "link": 7},
            ],
            "outputs": [{"name": "LATENT", "type": "LATENT", "slot_index": 0, "links": [8]}],
            "properties": {"Node name for S&R": "KSampler"},
            "widgets_values": [int(seed), "randomize", int(steps), float(cfg), sampler_name, scheduler, 1],
        },
        # Cột 4 (x = 1340): VAEDecode -> SaveImage
        {
            "id": 8,
            "type": "VAEDecode",
            "pos": [1340, 40],
            "size": [220, 70],
            "flags": {},
            "order": 11,
            "mode": 0,
            "inputs": [
                {"name": "samples", "type": "LATENT", "link": 8},
                {"name": "vae", "type": "VAE", "link": 3},
            ],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "slot_index": 0, "links": [9]}],
            "properties": {"Node name for S&R": "VAEDecode"},
            "widgets_values": [],
        },
        {
            "id": 9,
            "type": "SaveImage",
            "pos": [1340, 175],
            "size": [420, 460],
            "flags": {},
            "order": 12,
            "mode": 0,
            "inputs": [{"name": "images", "type": "IMAGE", "link": 9}],
            "outputs": [],
            "properties": {"Node name for S&R": "SaveImage"},
            "widgets_values": [filename_prefix],
        },
    ]

    links = [
        [1, 1, 0, 13, 0, "MODEL"],
        [2, 2, 0, 4, 0, "CLIP"],
        [3, 3, 0, 8, 1, "VAE"],
        [4, 4, 0, 7, 1, "CONDITIONING"],
        [5, 4, 0, 5, 0, "CONDITIONING"],
        [6, 5, 0, 7, 2, "CONDITIONING"],
        [7, 6, 0, 7, 3, "LATENT"],
        [8, 7, 0, 8, 0, "LATENT"],
        [9, 8, 0, 9, 0, "IMAGE"],
        [10, 1, 0, 11, 0, "MODEL"],
        [11, 11, 0, 13, 1, "MODEL"],
        [12, 12, 0, 13, 2, "BOOLEAN"],
        [13, 13, 0, 7, 0, "MODEL"],
    ]

    return {
        "id": str(uuid.uuid4()),
        "revision": 0,
        "last_node_id": 13,
        "last_link_id": 13,
        "nodes": nodes,
        "links": links,
        "groups": [],
        "config": {},
        "extra": {"ds": {"scale": 0.78, "offset": [60, 40]}},
        "version": 0.4,
    }


def main() -> int:
    default_out = Path(__file__).resolve().parent / "workflows" / "01_Krea2_Tao_Anh_Goc_Co_Nut_LoRA.json"
    parser = argparse.ArgumentParser(description="Xuất file UI JSON kéo-thả ComfyUI cho Krea-2 Turbo + Toggle LoRA")
    parser.add_argument("--out", default=str(default_out), help="Đường dẫn file .json đầu ra")
    parser.add_argument("--lora", default=None, help="Tên file LoRA trong models/loras")
    parser.add_argument("--lora-strength", type=float, default=0.7, help="Cường độ LoRA (0.6-0.8 khuyến nghị)")
    parser.add_argument("--enable-lora", action="store_true", help="Mặc định bật LoRA thay vì tắt")
    parser.add_argument("--width", type=int, default=896, help="Chiều rộng ảnh")
    parser.add_argument("--height", type=int, default=1152, help="Chiều cao ảnh")
    parser.add_argument("--seed", type=int, default=42, help="Seed khởi tạo")
    parser.add_argument("--steps", type=int, default=8, help="Số bước lấy mẫu (Turbo mặc định 8)")
    parser.add_argument("--cfg", type=float, default=1.0, help="CFG (Turbo mặc định 1.0)")
    args = parser.parse_args()

    wf = build_krea2_turbo_ui_workflow(
        lora_name=args.lora,
        lora_strength=args.lora_strength,
        enable_lora=args.enable_lora,
        width=args.width,
        height=args.height,
        seed=args.seed,
        steps=args.steps,
        cfg=args.cfg,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(wf, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã xuất UI workflow Krea-2 Turbo ({len(wf['nodes'])} nodes, {len(wf['links'])} links) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
