#!/usr/bin/env python3
"""Trình xuất 2 Workflow UI kéo-thả cho ComfyUI để sửa biểu cảm khuôn mặt (Cách 1: Face Inpaint).

Vì Krea-2 Turbo và WAI Illustrious XL dùng kiến trúc Loader, CLIP, Negative và CFG/Sampler
khác nhau hoàn toàn nên tách riêng 2 file `.json`:
1. `krea2_face_inpaint_ui.json`: Cho ảnh gốc từ Krea-2 Turbo (+ nút gạt Bật/Tắt LoRA).
2. `wai_face_inpaint_ui.json`: Cho ảnh gốc từ WAI-SemiRealAnime / WAI-LuminousArt (+ Clip Skip -2).

Cả 2 đều dùng 100% node có sẵn trong ComfyUI 0.47.0 và ghép lại bằng `ImageCompositeMasked`
để khóa nguyên vẹn từng pixel cơ thể, trang phục/bikini, tóc ngoài vùng mask.
"""

import argparse
import json
from pathlib import Path
import uuid

LORAS_DIR = Path(
    r"D:\ComfyUI\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\ComfyUI\models\loras"
)

KREA2_HAPPY_POSITIVE = (
    "Close-up facial expression inpaint on an asian woman, a charming young Korean woman in "
    "her mid-20s with fair luminous porcelain skin, vivid emerald-green eyes, soft rosy blush, "
    "and a bright cheerful laughing smile with happy sparkling eyes and slightly parted smiling lips. "
    "Keep natural skin texture and soft diffused studio lighting matching the original photo."
)

WAI_HAPPY_POSITIVE = (
    "masterpiece, best quality, newest, absurdres, highres, semi-realistic, detailed face, "
    "1girl, solo, abigail (stardew valley), fair skin, vivid green eyes, light blush, "
    "bright cheerful laughing smile, happy sparkling eyes, slightly open mouth smiling joyfully, "
    "soft studio lighting"
)

WAI_INPAINT_NEGATIVE = (
    "worst quality, low quality, lowres, bad face, ugly face, asymmetric eyes, blurry, "
    "jpeg artifacts, distorted mouth, bad teeth, watermark, text, 3d"
)

EXPR_GUIDE_VI = """## Hướng dẫn đổi 10 biểu cảm bằng Face Inpaint

1. **Nạp & tô mask vùng mặt**:
   - Trong node **`Load Image (Ảnh gốc + Mask mặt)`**, chọn tấm ảnh Abigail chuẩn bạn đã chốt *(giữ nguyên ảnh này làm **Ô 1 - Bình thường**).*
   - **Chuột phải lên ảnh -> `Open in MaskEditor`**, dùng cọ tô kín **chỉ vùng mặt** (mắt, lông mày, mũi, má, miệng). Tránh tô lan ra tóc mái/viền cằm. Bấm **`Save to node`**.
2. **Đổi câu mô tả biểu cảm** trong ô **`Positive Prompt (Biểu cảm)`** & **`denoise`** trong `KSampler`:
   - **Ô 2 (Cười tươi)**: `bright cheerful laughing smile, happy sparkling eyes` (`denoise = 0.55`)
   - **Ô 3 (Buồn)**: `sad downcast expression, furrowed worried eyebrows, glistening teary eyes` (`0.55`)
   - **Ô 4 (Khó chịu)**: `annoyed grumpy expression, furrowed eyebrows, slight pouty frown` (`0.50`)
   - **Ô 5 (Đỏ mặt)**: `heavy rosy pink blush across cheeks and nose, shy flustered expression` (`0.60`)
   - **Ô 6 (Phồng má giận)**: `cute angry pouting expression, puffed cheeks, furrowed eyebrows` (`0.65`)
   - **Ô 7 (Điềm tĩnh)**: `calm serene expression, relaxed eyes, softly closed neutral lips` (`0.45`)
   - **Ô 8 (Ngạc nhiên)**: `surprised shocked expression, wide open emerald eyes, raised eyebrows` (`0.60`)
   - **Ô 9 (Mỉm cười ấm)**: `soft gentle warm smile, affectionate eyes, relaxed happy expression` (`0.48`)
   - **Ô 10 (Lo lắng)**: `mildly worried uneasy expression, slightly raised inner eyebrows` (`0.50`)
3. **Khóa pixel thân người**: Node `ImageCompositeMasked` chỉ dán vùng mặt vừa vẽ lại lên ảnh gốc, giữ 100% cơ thể, tóc và trang phục/bikini nguyên vẹn!
"""


class UIGraphBuilder:
    """Bộ dựng LiteGraph UI JSON an toàn, tự động đồng bộ node ID và link ID hai chiều."""

    def __init__(self, scale: float = 0.72) -> None:
        self.nodes: list[dict] = []
        self.links: list[list] = []
        self._node_map: dict[int, dict] = {}
        self._next_node_id = 1
        self._next_link_id = 1
        self._scale = scale

    def add_node(
        self,
        node_type: str,
        pos: list[int],
        size: list[int],
        inputs: list[tuple[str, str, dict | None]] | None = None,
        outputs: list[tuple[str, str]] | None = None,
        widgets_values: list | None = None,
        title: str | None = None,
        color: str | None = None,
        bgcolor: str | None = None,
        is_note: bool = False,
    ) -> int:
        nid = self._next_node_id
        self._next_node_id += 1

        in_list = []
        for name, typ, widget_meta in inputs or []:
            entry = {"name": name, "type": typ, "link": None}
            if widget_meta is not None:
                entry["widget"] = widget_meta
            in_list.append(entry)

        out_list = []
        for idx, (name, typ) in enumerate(outputs or []):
            out_list.append({"name": name, "type": typ, "slot_index": idx, "links": []})

        node: dict = {
            "id": nid,
            "type": node_type,
            "pos": pos,
            "size": size,
            "flags": {},
            "order": len(self.nodes),
            "mode": 0,
            "inputs": in_list,
            "outputs": out_list,
            "properties": {} if is_note else {"Node name for S&R": node_type},
            "widgets_values": widgets_values if widgets_values is not None else [],
        }
        if title:
            node["title"] = title
        if color:
            node["color"] = color
        if bgcolor:
            node["bgcolor"] = bgcolor

        self.nodes.append(node)
        self._node_map[nid] = node
        return nid

    def connect(self, src_id: int, src_slot: int, dst_id: int, dst_slot: int) -> int:
        src_out = self._node_map[src_id]["outputs"][src_slot]
        dst_in = self._node_map[dst_id]["inputs"][dst_slot]
        if src_out["type"] != dst_in["type"]:
            raise ValueError(
                f"Lech kieu noi: node {src_id}:{src_slot} ({src_out['type']}) -> "
                f"node {dst_id}:{dst_slot} ({dst_in['type']})"
            )
        lid = self._next_link_id
        self._next_link_id += 1
        src_out["links"].append(lid)
        dst_in["link"] = lid
        self.links.append([lid, src_id, src_slot, dst_id, dst_slot, src_out["type"]])
        return lid

    def to_dict(self) -> dict:
        return {
            "id": str(uuid.uuid4()),
            "revision": 0,
            "last_node_id": self._next_node_id - 1,
            "last_link_id": self._next_link_id - 1,
            "nodes": self.nodes,
            "links": self.links,
            "groups": [],
            "config": {},
            "extra": {"ds": {"scale": self._scale, "offset": [40, 40]}},
            "version": 0.4,
        }


def _detect_default_lora() -> str:
    if LORAS_DIR.is_dir():
        candidates = sorted(
            p.name for p in LORAS_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors"
        )
        if candidates:
            return candidates[0]
    return "AsianMix_Krea2_Turbo_v6.safetensors"


def _attach_soft_mask_inpaint_chain(
    g: UIGraphBuilder,
    model_src: tuple[int, int],
    pos_src: tuple[int, int],
    neg_src: tuple[int, int],
    vae_src: tuple[int, int],
    sampler_values: list,
    filename_prefix: str,
    note_text: str,
    input_image_name: str = "example.png",
) -> None:
    """Nối chuỗi LoadImage -> Làm mềm Mask mặt -> VAEEncode -> SetLatentNoiseMask -> KSampler -> Ghép khóa pixel."""
    # Cột 2 dưới phần prompt: Nạp ảnh gốc + MaskEditor
    n_load = g.add_node(
        "LoadImage",
        pos=[470, 520],
        size=[380, 340],
        outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
        widgets_values=[input_image_name, "image"],
        title="Load Image (Ảnh gốc + Mask mặt)",
        color="#2a363b",
        bgcolor="#3b4d54",
    )

    # Cột 3 (x = 950): Chuỗi làm mềm viền mask + Mã hóa ảnh gốc
    n_grow = g.add_node(
        "GrowMask",
        pos=[950, 40],
        size=[280, 100],
        inputs=[("mask", "MASK", None)],
        outputs=[("MASK", "MASK")],
        widgets_values=[4, True],
        title="GrowMask (Nới nhẹ 4px)",
    )
    n_m2i = g.add_node(
        "MaskToImage",
        pos=[950, 180],
        size=[280, 60],
        inputs=[("mask", "MASK", None)],
        outputs=[("IMAGE", "IMAGE")],
    )
    n_blur = g.add_node(
        "ImageBlur",
        pos=[950, 280],
        size=[280, 100],
        inputs=[("image", "IMAGE", None)],
        outputs=[("IMAGE", "IMAGE")],
        widgets_values=[12, 6.0],
        title="ImageBlur (Làm mềm viền mask)",
    )
    n_i2m = g.add_node(
        "ImageToMask",
        pos=[950, 420],
        size=[280, 75],
        inputs=[("image", "IMAGE", None)],
        outputs=[("MASK", "MASK")],
        widgets_values=["red"],
    )
    n_enc = g.add_node(
        "VAEEncode",
        pos=[950, 540],
        size=[280, 70],
        inputs=[("pixels", "IMAGE", None), ("vae", "VAE", None)],
        outputs=[("LATENT", "LATENT")],
    )
    n_setmask = g.add_node(
        "SetLatentNoiseMask",
        pos=[950, 650],
        size=[280, 70],
        inputs=[("samples", "LATENT", None), ("mask", "MASK", None)],
        outputs=[("LATENT", "LATENT")],
        title="SetLatentNoiseMask (Chỉ vẽ vùng Mask)",
    )

    # Cột 4 (x = 1290): KSampler Inpaint + Ghi chú hướng dẫn 10 biểu cảm
    n_sampler = g.add_node(
        "KSampler",
        pos=[1290, 40],
        size=[330, 300],
        inputs=[
            ("model", "MODEL", None),
            ("positive", "CONDITIONING", None),
            ("negative", "CONDITIONING", None),
            ("latent_image", "LATENT", None),
        ],
        outputs=[("LATENT", "LATENT")],
        widgets_values=sampler_values,
        title="KSampler (Face Inpaint)",
    )
    g.add_node(
        "MarkdownNote",
        pos=[1290, 390],
        size=[440, 470],
        widgets_values=[note_text],
        title="Bảng nhắc 10 biểu cảm & Denoise",
        color="#222",
        bgcolor="#000",
        is_note=True,
    )

    # Cột 5 (x = 1790): VAEDecode -> ImageCompositeMasked (khóa 100% pixel ngoài mặt) -> SaveImage
    n_dec = g.add_node(
        "VAEDecode",
        pos=[1790, 40],
        size=[260, 70],
        inputs=[("samples", "LATENT", None), ("vae", "VAE", None)],
        outputs=[("IMAGE", "IMAGE")],
    )
    n_comp = g.add_node(
        "ImageCompositeMasked",
        pos=[1790, 150],
        size=[320, 165],
        inputs=[("destination", "IMAGE", None), ("source", "IMAGE", None), ("mask", "MASK", None)],
        outputs=[("IMAGE", "IMAGE")],
        widgets_values=[0, 0, False],
        title="ImageCompositeMasked (Khóa thân & nền)",
        color="#232",
        bgcolor="#353",
    )
    n_save = g.add_node(
        "SaveImage",
        pos=[1790, 360],
        size=[420, 470],
        inputs=[("images", "IMAGE", None)],
        outputs=[],
        widgets_values=[filename_prefix],
    )

    # Kết nối chuỗi Soft Mask + Encode + Inpaint + Composite
    g.connect(n_load, 1, n_grow, 0)
    g.connect(n_grow, 0, n_m2i, 0)
    g.connect(n_m2i, 0, n_blur, 0)
    g.connect(n_blur, 0, n_i2m, 0)

    g.connect(n_load, 0, n_enc, 0)
    g.connect(vae_src[0], vae_src[1], n_enc, 1)
    g.connect(n_enc, 0, n_setmask, 0)
    g.connect(n_i2m, 0, n_setmask, 1)

    g.connect(model_src[0], model_src[1], n_sampler, 0)
    g.connect(pos_src[0], pos_src[1], n_sampler, 1)
    g.connect(neg_src[0], neg_src[1], n_sampler, 2)
    g.connect(n_setmask, 0, n_sampler, 3)

    g.connect(n_sampler, 0, n_dec, 0)
    g.connect(vae_src[0], vae_src[1], n_dec, 1)

    g.connect(n_load, 0, n_comp, 0)
    g.connect(n_dec, 0, n_comp, 1)
    g.connect(n_i2m, 0, n_comp, 2)
    g.connect(n_comp, 0, n_save, 0)


def build_krea2_face_inpaint_ui_workflow(
    positive: str = KREA2_HAPPY_POSITIVE,
    unet_name: str = "krea2_photographic_turbo_fp8_scaled.safetensors",
    clip_name: str = "qwen3vl_4b_fp8_scaled.safetensors",
    vae_name: str = "qwen_image_vae.safetensors",
    lora_name: str | None = None,
    lora_strength: float = 0.7,
    enable_lora: bool = False,
    seed: int = 42,
    steps: int = 8,
    cfg: float = 1.0,
    sampler_name: str = "res_multistep",
    scheduler: str = "simple",
    denoise: float = 0.55,
    input_image_name: str = "example.png",
    filename_prefix: str = "Krea2_Abigail_Expr",
) -> dict:
    """Dựng UI workflow Face Inpaint dành cho Krea-2 Photographic Turbo (có sẵn Switch Bật/Tắt LoRA)."""
    resolved_lora = lora_name.strip() if (lora_name and lora_name.strip()) else _detect_default_lora()
    lora_flag = bool(enable_lora)
    g = UIGraphBuilder(scale=0.68)

    # Cột 1 (x = 40): Bộ nạp Krea-2 + LoRA Switch + CLIP(krea2) + VAE
    n_unet = g.add_node(
        "UNETLoader",
        pos=[40, 40],
        size=[380, 90],
        outputs=[("MODEL", "MODEL")],
        widgets_values=[unet_name, "default"],
    )
    n_lora = g.add_node(
        "LoraLoaderModelOnly",
        pos=[40, 175],
        size=[380, 110],
        inputs=[("model", "MODEL", None)],
        outputs=[("MODEL", "MODEL")],
        widgets_values=[resolved_lora, float(lora_strength)],
        title="LoRA (Krea-2 Only)",
    )
    n_toggle = g.add_node(
        "PrimitiveBoolean",
        pos=[40, 325],
        size=[380, 90],
        outputs=[("BOOLEAN", "BOOLEAN")],
        widgets_values=[lora_flag],
        title="Bật LoRA? (Enable LoRA)",
        color="#2a363b",
        bgcolor="#3b4d54",
    )
    n_clip = g.add_node(
        "CLIPLoader",
        pos=[40, 465],
        size=[380, 110],
        outputs=[("CLIP", "CLIP")],
        widgets_values=[clip_name, "krea2", "default"],
    )
    n_vae = g.add_node(
        "VAELoader",
        pos=[40, 625],
        size=[380, 75],
        outputs=[("VAE", "VAE")],
        widgets_values=[vae_name],
    )

    # Cột 2 (x = 470): Switch LoRA + Positive Prompt + ConditioningZeroOut
    n_switch = g.add_node(
        "ComfySwitchNode",
        pos=[470, 40],
        size=[380, 115],
        inputs=[
            ("on_false", "MODEL", None),
            ("on_true", "MODEL", None),
            ("switch", "BOOLEAN", {"name": "switch"}),
        ],
        outputs=[("output", "MODEL")],
        widgets_values=[lora_flag],
        title="Switch Model (Tắt / Bật LoRA)",
    )
    n_pos = g.add_node(
        "CLIPTextEncode",
        pos=[470, 195],
        size=[380, 200],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[positive],
        title="Positive Prompt (Biểu cảm)",
        color="#232",
        bgcolor="#353",
    )
    n_zero = g.add_node(
        "ConditioningZeroOut",
        pos=[470, 425],
        size=[320, 55],
        inputs=[("conditioning", "CONDITIONING", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        title="Negative (ZeroOut cho CFG=1)",
    )

    g.connect(n_unet, 0, n_lora, 0)
    g.connect(n_unet, 0, n_switch, 0)
    g.connect(n_lora, 0, n_switch, 1)
    g.connect(n_toggle, 0, n_switch, 2)
    g.connect(n_clip, 0, n_pos, 0)
    g.connect(n_pos, 0, n_zero, 0)

    krea2_note = (
        "**Model đang dùng: Krea-2 Photographic Turbo** (`Steps=8`, `CFG=1.0`).\n"
        "- **Cặp `sampler_name + scheduler`**: `res_multistep + simple` *(sắc nét, khuyên dùng)* | `euler + simple` *(mặc định ổn định)* | `er_sde + simple` *(da thật)* | `dpmpp_2m + beta` *(tương phản rõ)*.\n"
        "- Nếu ảnh gốc trước đó bạn tạo có bật **Asian Mix LoRA**, hãy gạt **`Bật LoRA? = true`** "
        "và chọn đúng file LoRA để khuôn mặt mới khớp phong cách da/mắt với ảnh gốc.\n\n"
        + EXPR_GUIDE_VI
    )
    _attach_soft_mask_inpaint_chain(
        g=g,
        model_src=(n_switch, 0),
        pos_src=(n_pos, 0),
        neg_src=(n_zero, 0),
        vae_src=(n_vae, 0),
        sampler_values=[int(seed), "randomize", int(steps), float(cfg), sampler_name, scheduler, float(denoise)],
        filename_prefix=filename_prefix,
        note_text=krea2_note,
        input_image_name=input_image_name,
    )
    return g.to_dict()


def build_wai_face_inpaint_ui_workflow(
    positive: str = WAI_HAPPY_POSITIVE,
    negative: str = WAI_INPAINT_NEGATIVE,
    checkpoint: str = "WAI-SemiRealAnime-IL-v1.safetensors",
    clip_skip: int = -2,
    seed: int = 42,
    steps: int = 26,
    cfg: float = 6.0,
    sampler_name: str = "euler_ancestral",
    scheduler: str = "normal",
    denoise: float = 0.55,
    input_image_name: str = "example.png",
    filename_prefix: str = "WAI_Abigail_Expr",
) -> dict:
    """Dựng UI workflow Face Inpaint dành cho WAI Illustrious XL (Clip Skip -2 + Negative Prompt)."""
    g = UIGraphBuilder(scale=0.68)

    # Cột 1 (x = 40): Checkpoint trọn gói + Clip Skip (-2)
    n_ckpt = g.add_node(
        "CheckpointLoaderSimple",
        pos=[40, 40],
        size=[380, 110],
        outputs=[("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
        widgets_values=[checkpoint],
    )
    n_clipskip = g.add_node(
        "CLIPSetLastLayer",
        pos=[40, 200],
        size=[380, 75],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CLIP", "CLIP")],
        widgets_values=[int(clip_skip)],
        title="Clip Skip (-2 cho WAI)",
    )

    # Cột 2 (x = 470): Positive Prompt + Negative Prompt
    n_pos = g.add_node(
        "CLIPTextEncode",
        pos=[470, 40],
        size=[380, 210],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[positive],
        title="Positive Prompt (Biểu cảm)",
        color="#232",
        bgcolor="#353",
    )
    n_neg = g.add_node(
        "CLIPTextEncode",
        pos=[470, 285],
        size=[380, 185],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[negative],
        title="Negative Prompt (WAI)",
        color="#322",
        bgcolor="#533",
    )

    g.connect(n_ckpt, 1, n_clipskip, 0)
    g.connect(n_clipskip, 0, n_pos, 0)
    g.connect(n_clipskip, 0, n_neg, 0)

    wai_note = (
        "**Model đang dùng: WAI Illustrious XL** (`Steps=26`, `CFG=6.0`, `Clip Skip=-2`).\n"
        "- **Cặp `sampler_name + scheduler`**: `euler_ancestral + normal` *(chuẩn nhất cho WAI)* | `dpmpp_2m + karras` *(mịn, nét đậm)*.\n"
        "- Bạn có thể chọn `WAI-SemiRealAnime-IL-v1.safetensors` hoặc `WAI-LuminousArt-IL-v1.safetensors` "
        "ở node `CheckpointLoaderSimple` khớp với model đã tạo ảnh gốc.\n\n"
        + EXPR_GUIDE_VI
    )
    _attach_soft_mask_inpaint_chain(
        g=g,
        model_src=(n_ckpt, 0),
        pos_src=(n_pos, 0),
        neg_src=(n_neg, 0),
        vae_src=(n_ckpt, 2),
        sampler_values=[int(seed), "randomize", int(steps), float(cfg), sampler_name, scheduler, float(denoise)],
        filename_prefix=filename_prefix,
        note_text=wai_note,
        input_image_name=input_image_name,
    )
    return g.to_dict()


def main() -> int:
    wf_dir = Path(__file__).resolve().parent / "workflows"
    parser = argparse.ArgumentParser(description="Xuất 2 UI Workflow Face Inpaint (Krea-2 & WAI)")
    parser.add_argument("--out-dir", default=str(wf_dir), help="Thư mục lưu file .json")
    parser.add_argument("--denoise", type=float, default=0.55, help="Mức denoise inpaint mặt (0.45-0.65)")
    parser.add_argument("--wai-checkpoint", default="WAI-SemiRealAnime-IL-v1.safetensors", help="Checkpoint WAI")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    krea2_wf = build_krea2_face_inpaint_ui_workflow(denoise=args.denoise)
    krea2_path = out_dir / "02_Krea2_Sua_Bieu_Cam_Mat_Inpaint.json"
    krea2_path.write_text(json.dumps(krea2_wf, indent=2, ensure_ascii=False), encoding="utf-8")

    wai_wf = build_wai_face_inpaint_ui_workflow(
        checkpoint=args.wai_checkpoint,
        denoise=args.denoise,
    )
    wai_path = out_dir / "03_WAI_Sua_Bieu_Cam_Mat_Inpaint.json"
    wai_path.write_text(json.dumps(wai_wf, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Đã xuất 2 UI workflow Face Inpaint:\n"
        f"- Krea-2 ({len(krea2_wf['nodes'])} nodes, {len(krea2_wf['links'])} links) -> {krea2_path}\n"
        f"- WAI ({len(wai_wf['nodes'])} nodes, {len(wai_wf['links'])} links) -> {wai_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
