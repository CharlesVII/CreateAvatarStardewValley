#!/usr/bin/env python3
"""Trình dựng đồ thị (Graph Builder) ComfyUI Bước 1:
Clip Skip (-2) + Sampler dpmpp_2m/karras + LoRA/VAE tùy chọn + Hires.fix 2 Pass.
Chạy tốt ngay trên RTX 3050 (6 GB VRAM) mà không cần tải thêm node ngoài.
"""

import argparse
import json
from pathlib import Path

DEFAULT_ABIGAIL_POSITIVE = (
    "1girl, solo, Abigail, young Korean woman in her mid-20s, fair porcelain skin, "
    "soft rosy blush, vivid emerald green eyes, long wavy lilac-violet hair, "
    "half-up hairstyle, muted teal ribbon bow clip on side of hair, black velvet choker "
    "with tiny silver amethyst pendant, wearing an open sleeveless dark indigo washed "
    "denim vest over a fitted charcoal ribbed crop tank top, slight bare midriff, "
    "fitted high-waisted olive-charcoal cargo pants with dark leather belt and subtle "
    "silver waist chain, natural realistic body proportions, slender hourglass figure, "
    "medium three-quarter shot, cowboy shot, head to mid-thigh framing, relaxed natural pose, "
    "slight contrapposto hip tilt, one hand gently lifting a wavy lilac hair strand near "
    "her collarbone, other thumb casually hooked into front pocket, slight head tilt, "
    "warm lively smile, looking at viewer, soft studio lighting, pure solid white background, "
    "simple background, no shadow"
)

DEFAULT_ABIGAIL_NEGATIVE = (
    "anime, cartoon, illustration, 3d, cgi, plastic skin, bad anatomy, deformed body, "
    "oversized head, tiny head, bad hands, extra fingers, fused fingers, stiff pose, "
    "arms straight down, close-up, portrait crop, waist-up, full body, feet, shoes, "
    "outdoor, beach, grey background, cast shadow, vignette, blurry, lowres, watermark, text"
)


def _round_to_8(value: float) -> int:
    return max(64, int(round(value / 8.0)) * 8)


def build_step1_hires_graph(
    positive: str,
    negative: str = "",
    checkpoint: str = "majicmix7.safetensors",
    width: int = 512,
    height: int = 512,
    steps: int = 25,
    cfg: float = 7.0,
    sampler_name: str = "dpmpp_2m",
    scheduler: str = "karras",
    seed: int = 42,
    clip_skip: int = -2,
    vae: str | None = None,
    lora: str | None = None,
    lora_strength_model: float = 0.8,
    lora_strength_clip: float = 0.8,
    hires_fix: bool = True,
    hires_scale: float = 2.0,
    hires_steps: int = 15,
    hires_denoise: float = 0.40,
    hires_upscale_method: str = "lanczos",
    upscale_model: str | None = None,
    filename_prefix: str = "step1_hires",
) -> dict:
    """Dựng dictionary ComfyUI API Workflow cho pipeline Bước 1 (Clip Skip + Hires.fix 2 bước)."""
    workflow: dict[str, dict] = {}
    next_id = 1

    def add_node(class_type: str, inputs: dict) -> str:
        nonlocal next_id
        nid = str(next_id)
        next_id += 1
        workflow[nid] = {"class_type": class_type, "inputs": inputs}
        return nid

    # 1. Nạp Checkpoint gốc -> trả về MODEL (slot 0), CLIP (slot 1), VAE (slot 2)
    ckpt_id = add_node("CheckpointLoaderSimple", {"ckpt_name": checkpoint})
    model_ref = [ckpt_id, 0]
    clip_ref = [ckpt_id, 1]
    vae_ref = [ckpt_id, 2]

    # 2. Tùy chọn gắn thêm LoRA để tinh chỉnh phong cách/chi tiết
    if lora and lora.strip():
        lora_id = add_node(
            "LoraLoader",
            {
                "lora_name": lora.strip(),
                "strength_model": float(lora_strength_model),
                "strength_clip": float(lora_strength_clip),
                "model": model_ref,
                "clip": clip_ref,
            },
        )
        model_ref = [lora_id, 0]
        clip_ref = [lora_id, 1]

    # 3. Tùy chọn thay VAE rời (ví dụ vae-ft-mse-840000-ema-pruned) giúp màu da trong hơn
    if vae and vae.strip():
        vae_id = add_node("VAELoader", {"vae_name": vae.strip()})
        vae_ref = [vae_id, 0]

    # 4. Clip Skip (-2 rất hợp cho majicmix7 / các model SD1.5 chân dung)
    if int(clip_skip) < -1:
        clip_id = add_node(
            "CLIPSetLastLayer",
            {
                "stop_at_clip_layer": int(clip_skip),
                "clip": clip_ref,
            },
        )
        clip_ref = [clip_id, 0]

    # 5. Mã hóa Positive / Negative Prompt thành Conditioning
    pos_id = add_node("CLIPTextEncode", {"text": positive, "clip": clip_ref})
    neg_id = add_node("CLIPTextEncode", {"text": negative, "clip": clip_ref})
    pos_ref = [pos_id, 0]
    neg_ref = [neg_id, 0]

    # 6. Khung Latent Pass 1 (512x512 để SD1.5 dựng đúng tỷ lệ cơ thể)
    latent_id = add_node(
        "EmptyLatentImage",
        {"width": int(width), "height": int(height), "batch_size": 1},
    )

    # 7. Pass 1: Lấy bố cục & dáng chuẩn
    ksampler1_id = add_node(
        "KSampler",
        {
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": 1.0,
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": [latent_id, 0],
        },
    )

    # 8. Giải mã Latent Pass 1 ra ảnh Pixel
    decode1_id = add_node("VAEDecode", {"samples": [ksampler1_id, 0], "vae": vae_ref})
    final_image_ref = [decode1_id, 0]

    # 9. Pass 2 (Hires.fix): Phóng to ảnh rồi tinh chỉnh chi tiết mắt, tóc, vải ở denoise thấp
    if hires_fix:
        if upscale_model and upscale_model.strip():
            up_loader_id = add_node("UpscaleModelLoader", {"model_name": upscale_model.strip()})
            up_img_id = add_node(
                "ImageUpscaleWithModel",
                {"upscale_model": [up_loader_id, 0], "image": final_image_ref},
            )
            target_w = _round_to_8(int(width) * float(hires_scale))
            target_h = _round_to_8(int(height) * float(hires_scale))
            scaled_id = add_node(
                "ImageScale",
                {
                    "image": [up_img_id, 0],
                    "upscale_method": hires_upscale_method,
                    "width": target_w,
                    "height": target_h,
                    "crop": "disabled",
                },
            )
        else:
            scaled_id = add_node(
                "ImageScaleBy",
                {
                    "image": final_image_ref,
                    "upscale_method": hires_upscale_method,
                    "scale_by": float(hires_scale),
                },
            )

        encode2_id = add_node("VAEEncode", {"pixels": [scaled_id, 0], "vae": vae_ref})
        ksampler2_id = add_node(
            "KSampler",
            {
                "seed": int(seed) + 1,
                "steps": int(hires_steps),
                "cfg": float(cfg),
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": float(hires_denoise),
                "model": model_ref,
                "positive": pos_ref,
                "negative": neg_ref,
                "latent_image": [encode2_id, 0],
            },
        )
        decode2_id = add_node("VAEDecode", {"samples": [ksampler2_id, 0], "vae": vae_ref})
        final_image_ref = [decode2_id, 0]

    # 10. Lưu ảnh đầu ra
    add_node("SaveImage", {"filename_prefix": filename_prefix, "images": final_image_ref})
    return workflow


def main() -> int:
    default_out = Path(__file__).resolve().parent / "workflows" / "04_SD15_MajicMix_HiresFix_2Buoc_API.json"
    parser = argparse.ArgumentParser(description="Xuất file API JSON cho đồ thị ComfyUI Bước 1 (Hires.fix)")
    parser.add_argument("--out", default=str(default_out), help="Đường dẫn file JSON đầu ra")
    parser.add_argument("--checkpoint", default="majicmix7.safetensors", help="Tên file checkpoint")
    parser.add_argument("--seed", type=int, default=42, help="Seed Pass 1")
    parser.add_argument("--width", type=int, default=512, help="Chiều rộng Pass 1")
    parser.add_argument("--height", type=int, default=512, help="Chiều cao Pass 1")
    parser.add_argument("--hires-scale", type=float, default=2.0, help="Hệ số phóng to Hires.fix")
    args = parser.parse_args()

    graph = build_step1_hires_graph(
        positive=DEFAULT_ABIGAIL_POSITIVE,
        negative=DEFAULT_ABIGAIL_NEGATIVE,
        checkpoint=args.checkpoint,
        width=args.width,
        height=args.height,
        seed=args.seed,
        hires_scale=args.hires_scale,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã xuất graph Bước 1 ({len(graph)} nodes) tới: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
