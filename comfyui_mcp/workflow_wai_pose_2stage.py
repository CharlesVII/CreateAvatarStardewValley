#!/usr/bin/env python3
"""Trình xuất Workflow UI kéo-thả cho ComfyUI: Đổi Pose + Biểu cảm cho WAI (2 Tầng).

Xuất file:
  tools/comfyui_mcp/workflows/06_WAI_Doi_Pose_Va_Bieu_Cam_2Tang.json

Cơ chế 2 tầng (100% node native ComfyUI 0.47.0, không cần custom node ngoài):
- Tầng 1 (`FLUX.2 Klein 9B Base`, Full 24 steps, CFG 4.5, `ReferenceLatent`):
    Nhận Ảnh 1 (ảnh gốc WAI) + tùy chọn Ảnh 2 (dáng Pose/Depth mẫu) để đổi đúng
    Pose + Biểu cảm trong khi khóa nguyên khuôn mặt, tóc, phụ kiện và trang phục.
- Tầng 2 (`WAI Illustrious XL` Refine Pass, Clip Skip -2, `denoise = 0.32`):
    Nhận trực tiếp ảnh từ Tầng 1 và tô lại 100% nét vẽ, mắt, đổ bóng đặc trưng của
    `WAI-SemiRealAnime-IL-v1` hoặc `WAI-LuminousArt-IL-v1` mà không làm sai lệch dáng mới.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import uuid

STAGE1_POSITIVE_PROMPT = (
    "Strictly preserve the exact 2D anime semi-realistic illustration art style, clean lineart, "
    "shading, and color palette of image 1 (do not convert to photorealistic or 3D). Keep the "
    "exact same girl from image 1 with identical face, eyes, hairstyle, hair ribbon, accessories, "
    "outfit details, three-quarter camera framing, soft studio lighting, and pure solid white "
    "background. Change only her pose and facial expression: she tilts her head playfully with both "
    "hands gently raised near her collarbone, beaming with a bright cheerful open-mouth smile and "
    "happy sparkling eyes looking at the viewer."
)

STAGE2_POSITIVE_PROMPT = (
    "masterpiece, best quality, newest, absurdres, highres, semi-realistic anime illustration, "
    "detailed face, clean lineart, 1girl, solo, looking at viewer, bright cheerful open-mouth smile, "
    "happy sparkling eyes, soft studio lighting, simple white background"
)

STAGE2_NEGATIVE_PROMPT = (
    "worst quality, low quality, lowres, bad anatomy, bad hands, extra fingers, bad face, "
    "ugly face, asymmetric eyes, blurry, jpeg artifacts, watermark, text, photorealistic, 3d render"
)

NOTE_TEXT = """## Hướng dẫn 06_WAI (Đổi Pose + Biểu cảm 2 Tầng)

### 1. Cơ chế 2 tầng (100% Node Native — Không cần Custom Node)
- **Tầng 1 (`FLUX.2 Klein 9B Base`)**: Khóa ngoại hình nhân vật + trang phục + phụ kiện từ **Ảnh 1** và đổi đúng **Pose + Biểu cảm** mới (có kết quả trung gian ở ô `Xem trước Tầng 1`).
- **Tầng 2 (`WAI Illustrious XL`)**: Tô lại toàn bộ nét vẽ, đôi mắt và bảng màu chuẩn **WAI** lên khung hình vừa đổi pose ở Tầng 1 (`denoise = 0.32`, `Clip Skip = -2`).
- *Không cần tải thêm model mới ngoài 3 file của `05_Flux2_Klein9B` + checkpoint WAI sẵn có.*

### 2. Chọn Checkpoint WAI ở Tầng 2
- **`WAI-SemiRealAnime-IL-v1.safetensors`**: Giữ nguyên prompt mặc định ở Tầng 1 & Tầng 2.
- **`WAI-LuminousArt-IL-v1.safetensors`** *(thuần anime 2D)*: Xóa chữ `semi-realistic` ở prompt Tầng 2 và hạ `denoise` khoảng `0.32 – 0.36` để nét lineart 2D lên sắc nét nhất.

### 3. Tinh chỉnh `denoise` ở Tầng 2 (`KSampler`)
- **`0.25 – 0.28`**: Bám sát tuyệt đối chi tiết nhỏ từ Tầng 1.
- **`0.32`** *(khuyên dùng)*: Cân bằng tốt nhất giữa giữ đúng chi tiết và trả lại nét WAI.
- **`0.35 – 0.38`**: Nét vẽ anime/WAI đậm rõ hơn; **tránh vượt quá `0.42`** để không bị xê dịch tay hoặc mặt.

### 4. Hai chế độ đổi Pose (gạt `Dùng Ảnh 2 làm Pose mẫu?`)
- **`false` (1 Ảnh + Mô tả chữ)**: Đổi phần mô tả pose & biểu cảm ở **cả prompt Tầng 1 và prompt Tầng 2** cho khớp nhau.
- **`true` (2 Ảnh — Khóa Pose theo Ảnh 2)**: Nạp ảnh dáng mẫu vào **`Ảnh 2: Dáng Pose/Depth mẫu`** để ép đúng tư thế tay/đầu.
"""


class UIGraphBuilder:
    """Bộ dựng LiteGraph UI JSON an toàn, tự động đồng bộ node ID và link ID hai chiều."""

    def __init__(self, scale: float = 0.5) -> None:
        self.nodes: list[dict] = []
        self.links: list[list] = []
        self.groups: list[dict] = []
        self._node_map: dict[int, dict] = {}
        self._next_node_id = 1
        self._next_link_id = 1
        self._next_group_id = 1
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
        models: list[dict] | None = None,
    ) -> int:
        nid = self._next_node_id
        self._next_node_id += 1

        in_list = []
        for name, typ, widget_meta in inputs or []:
            entry: dict = {"name": name, "type": typ, "link": None}
            if widget_meta is not None:
                entry["widget"] = widget_meta
            in_list.append(entry)

        out_list = []
        for idx, (name, typ) in enumerate(outputs or []):
            out_list.append({"name": name, "type": typ, "slot_index": idx, "links": []})

        properties: dict = {} if is_note else {"Node name for S&R": node_type}
        if models:
            properties["models"] = models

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
            "properties": properties,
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

    def add_group(self, title: str, bounding: list[int], color: str) -> None:
        gid = self._next_group_id
        self._next_group_id += 1
        self.groups.append(
            {
                "id": gid,
                "title": title,
                "bounding": bounding,
                "color": color,
                "flags": {},
            }
        )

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
            "groups": self.groups,
            "config": {},
            "extra": {"ds": {"scale": self._scale, "offset": [40, 60]}},
            "version": 0.4,
        }


def build_wai_pose_2stage_ui() -> dict:
    """Dựng đồ thị UI ComfyUI 2 tầng (Klein 9B Base + WAI Illustrious XL, 36 nodes)."""
    g = UIGraphBuilder()

    # =========================================================================
    # TẦNG 1 (Cột 1-5): FLUX.2 Klein 9B Base — Đổi Pose + Biểu cảm & Khóa đồ
    # =========================================================================
    n_unet = g.add_node(
        "UNETLoader",
        pos=[40, 40],
        size=[380, 95],
        outputs=[("MODEL", "MODEL")],
        widgets_values=["flux-2-klein-base-9b-fp8.safetensors", "default"],
        models=[
            {
                "name": "flux-2-klein-base-9b-fp8.safetensors",
                "url": "https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8/resolve/main/flux-2-klein-base-9b-fp8.safetensors",
                "directory": "diffusion_models",
            }
        ],
    )
    n_clip = g.add_node(
        "CLIPLoader",
        pos=[40, 185],
        size=[380, 115],
        outputs=[("CLIP", "CLIP")],
        widgets_values=["qwen_3_8b_fp8mixed.safetensors", "flux2", "default"],
        models=[
            {
                "name": "qwen_3_8b_fp8mixed.safetensors",
                "url": "https://huggingface.co/Comfy-Org/flux2-klein-9B/resolve/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
                "directory": "text_encoders",
            }
        ],
    )
    n_vae = g.add_node(
        "VAELoader",
        pos=[40, 350],
        size=[380, 80],
        outputs=[("VAE", "VAE")],
        widgets_values=["full_encoder_small_decoder.safetensors"],
        models=[
            {
                "name": "full_encoder_small_decoder.safetensors",
                "url": "https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/resolve/main/full_encoder_small_decoder.safetensors",
                "directory": "vae",
            }
        ],
    )
    n_toggle = g.add_node(
        "PrimitiveBoolean",
        pos=[40, 480],
        size=[380, 90],
        outputs=[("BOOLEAN", "BOOLEAN")],
        widgets_values=[False],
        title="Dùng Ảnh 2 làm Pose mẫu? (false = 1 ảnh)",
        color="#2a363b",
        bgcolor="#3b4d54",
    )

    # Cột 2 (x=470): Ảnh tham chiếu + Prompt Tầng 1
    n_img1 = g.add_node(
        "LoadImage",
        pos=[470, 40],
        size=[380, 340],
        outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
        widgets_values=["example.png", "image"],
        title="Ảnh 1: Nhân vật gốc từ WAI",
        color="#2a363b",
        bgcolor="#3b4d54",
    )
    n_img2 = g.add_node(
        "LoadImage",
        pos=[470, 430],
        size=[380, 340],
        outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
        widgets_values=["example.png", "image"],
        title="Ảnh 2: Dáng Pose/Depth mẫu (khi bật true)",
        color="#2a363b",
        bgcolor="#3b4d54",
    )
    n_pos1 = g.add_node(
        "CLIPTextEncode",
        pos=[470, 820],
        size=[380, 230],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[STAGE1_POSITIVE_PROMPT],
        title="Tầng 1: Positive Prompt (Đổi Pose + Biểu cảm, giữ style WAI)",
        color="#232",
        bgcolor="#353",
    )
    n_neg1 = g.add_node(
        "CLIPTextEncode",
        pos=[470, 1090],
        size=[380, 110],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[""],
        title="Tầng 1: Negative Prompt (Để trống theo chuẩn Base)",
        color="#322",
        bgcolor="#533",
    )

    # Cột 3 (x=910): Scale, VAE Encode, ReferenceLatent
    n_scale1 = g.add_node(
        "ImageScaleToTotalPixels",
        pos=[910, 40],
        size=[320, 120],
        inputs=[("image", "IMAGE", None)],
        outputs=[("IMAGE", "IMAGE")],
        widgets_values=["lanczos", 1.0, 16],
        title="Scale Ảnh 1 (~1MP, bội số 16)",
    )
    n_enc1 = g.add_node(
        "VAEEncode",
        pos=[910, 200],
        size=[320, 70],
        inputs=[("pixels", "IMAGE", None), ("vae", "VAE", None)],
        outputs=[("LATENT", "LATENT")],
        title="VAE Encode (Ảnh 1 - Nhân vật)",
    )
    n_scale2 = g.add_node(
        "ImageScaleToTotalPixels",
        pos=[910, 320],
        size=[320, 120],
        inputs=[("image", "IMAGE", None)],
        outputs=[("IMAGE", "IMAGE")],
        widgets_values=["lanczos", 1.0, 16],
        title="Scale Ảnh 2 (~1MP, bội số 16)",
    )
    n_enc2 = g.add_node(
        "VAEEncode",
        pos=[910, 480],
        size=[320, 70],
        inputs=[("pixels", "IMAGE", None), ("vae", "VAE", None)],
        outputs=[("LATENT", "LATENT")],
        title="VAE Encode (Ảnh 2 - Pose mẫu)",
    )
    n_ref1_pos = g.add_node(
        "ReferenceLatent",
        pos=[910, 610],
        size=[320, 80],
        inputs=[("conditioning", "CONDITIONING", None), ("latent", "LATENT", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        title="Ref 1 -> Positive (Khóa Nhân vật)",
    )
    n_ref1_neg = g.add_node(
        "ReferenceLatent",
        pos=[910, 730],
        size=[320, 80],
        inputs=[("conditioning", "CONDITIONING", None), ("latent", "LATENT", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        title="Ref 1 -> Negative (Khóa Nhân vật)",
    )
    n_ref2_pos = g.add_node(
        "ReferenceLatent",
        pos=[910, 850],
        size=[320, 80],
        inputs=[("conditioning", "CONDITIONING", None), ("latent", "LATENT", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        title="Ref 2 -> Positive (+ Ảnh Pose mẫu)",
    )
    n_ref2_neg = g.add_node(
        "ReferenceLatent",
        pos=[910, 970],
        size=[320, 80],
        inputs=[("conditioning", "CONDITIONING", None), ("latent", "LATENT", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        title="Ref 2 -> Negative (+ Ảnh Pose mẫu)",
    )

    # Cột 4 (x=1290): Switch 1/2 ảnh, Size, Guider, Scheduler
    n_sw_pos = g.add_node(
        "ComfySwitchNode",
        pos=[1290, 40],
        size=[330, 115],
        inputs=[
            ("on_false", "CONDITIONING", None),
            ("on_true", "CONDITIONING", None),
            ("switch", "BOOLEAN", {"name": "switch"}),
        ],
        outputs=[("output", "CONDITIONING")],
        widgets_values=[False],
        title="Switch Positive (1 Ảnh / 2 Ảnh)",
    )
    n_sw_neg = g.add_node(
        "ComfySwitchNode",
        pos=[1290, 195],
        size=[330, 115],
        inputs=[
            ("on_false", "CONDITIONING", None),
            ("on_true", "CONDITIONING", None),
            ("switch", "BOOLEAN", {"name": "switch"}),
        ],
        outputs=[("output", "CONDITIONING")],
        widgets_values=[False],
        title="Switch Negative (1 Ảnh / 2 Ảnh)",
    )
    n_size = g.add_node(
        "GetImageSize",
        pos=[1290, 355],
        size=[330, 95],
        inputs=[("image", "IMAGE", None)],
        outputs=[("width", "INT"), ("height", "INT"), ("batch_size", "INT")],
        title="Lấy kích thước Ảnh 1",
    )
    n_latent = g.add_node(
        "EmptyFlux2LatentImage",
        pos=[1290, 495],
        size=[330, 125],
        inputs=[
            ("width", "INT", {"name": "width"}),
            ("height", "INT", {"name": "height"}),
        ],
        outputs=[("LATENT", "LATENT")],
        widgets_values=[896, 1152, 1],
        title="Empty Flux 2 Latent (Tự khớp size Ảnh 1)",
    )
    n_guider = g.add_node(
        "CFGGuider",
        pos=[1290, 665],
        size=[330, 130],
        inputs=[
            ("model", "MODEL", None),
            ("positive", "CONDITIONING", None),
            ("negative", "CONDITIONING", None),
        ],
        outputs=[("GUIDER", "GUIDER")],
        widgets_values=[4.5],
        title="Tầng 1: CFG Guider (Base 9B: 4.0–5.0)",
    )
    n_sched = g.add_node(
        "Flux2Scheduler",
        pos=[1290, 840],
        size=[330, 125],
        inputs=[
            ("width", "INT", {"name": "width"}),
            ("height", "INT", {"name": "height"}),
        ],
        outputs=[("SIGMAS", "SIGMAS")],
        widgets_values=[24, 896, 1152],
        title="Tầng 1: Flux2Scheduler (24–28 steps)",
    )
    n_sampler_sel = g.add_node(
        "KSamplerSelect",
        pos=[1290, 1005],
        size=[330, 75],
        outputs=[("SAMPLER", "SAMPLER")],
        widgets_values=["euler"],
        title="Tầng 1: Sampler (euler / res_multistep)",
    )
    n_noise = g.add_node(
        "RandomNoise",
        pos=[1290, 1120],
        size=[330, 95],
        outputs=[("NOISE", "NOISE")],
        widgets_values=[42, "randomize"],
        title="Tầng 1: Random Noise (Seed)",
    )

    # Cột 5 (x=1690): SamplerCustomAdvanced, Decode, Preview trung gian
    n_sample1 = g.add_node(
        "SamplerCustomAdvanced",
        pos=[1690, 40],
        size=[380, 155],
        inputs=[
            ("noise", "NOISE", None),
            ("guider", "GUIDER", None),
            ("sampler", "SAMPLER", None),
            ("sigmas", "SIGMAS", None),
            ("latent_image", "LATENT", None),
        ],
        outputs=[("output", "LATENT"), ("denoised_output", "LATENT")],
        title="Tầng 1: SamplerCustomAdvanced (Klein 9B Base)",
    )
    n_decode1 = g.add_node(
        "VAEDecode",
        pos=[1690, 235],
        size=[380, 75],
        inputs=[("samples", "LATENT", None), ("vae", "VAE", None)],
        outputs=[("IMAGE", "IMAGE")],
        title="Tầng 1: VAE Decode",
    )
    n_preview1 = g.add_node(
        "PreviewImage",
        pos=[1690, 350],
        size=[380, 420],
        inputs=[("images", "IMAGE", None)],
        title="Xem trước Tầng 1 (Trước khi WAI tô nét)",
    )

    # =========================================================================
    # TẦNG 2 (Cột 6-7): WAI Illustrious XL Refine Pass — Khôi phục 100% nét WAI
    # =========================================================================
    n_wai_ckpt = g.add_node(
        "CheckpointLoaderSimple",
        pos=[2180, 40],
        size=[380, 110],
        outputs=[("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
        widgets_values=["WAI-SemiRealAnime-IL-v1.safetensors"],
        title="Tầng 2: Chọn Model WAI (SemiReal / LuminousArt)",
        color="#2a363b",
        bgcolor="#3b4d54",
    )
    n_clip_skip = g.add_node(
        "CLIPSetLastLayer",
        pos=[2180, 195],
        size=[380, 75],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CLIP", "CLIP")],
        widgets_values=[-2],
        title="Tầng 2: Clip Skip (-2 cho WAI)",
    )
    n_pos2 = g.add_node(
        "CLIPTextEncode",
        pos=[2180, 315],
        size=[380, 220],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[STAGE2_POSITIVE_PROMPT],
        title="Tầng 2: Positive Prompt WAI (Khớp biểu cảm + nét WAI)",
        color="#232",
        bgcolor="#353",
    )
    n_neg2 = g.add_node(
        "CLIPTextEncode",
        pos=[2180, 575],
        size=[380, 175],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[STAGE2_NEGATIVE_PROMPT],
        title="Tầng 2: Negative Prompt WAI",
        color="#322",
        bgcolor="#533",
    )
    n_enc2_wai = g.add_node(
        "VAEEncode",
        pos=[2180, 795],
        size=[380, 75],
        inputs=[("pixels", "IMAGE", None), ("vae", "VAE", None)],
        outputs=[("LATENT", "LATENT")],
        title="Tầng 2: VAE Encode (Nhận ảnh từ Tầng 1)",
    )

    n_ksampler2 = g.add_node(
        "KSampler",
        pos=[2630, 40],
        size=[360, 300],
        inputs=[
            ("model", "MODEL", None),
            ("positive", "CONDITIONING", None),
            ("negative", "CONDITIONING", None),
            ("latent_image", "LATENT", None),
        ],
        outputs=[("LATENT", "LATENT")],
        widgets_values=[42, "randomize", 24, 6.0, "euler_ancestral", "normal", 0.32],
        title="Tầng 2: KSampler WAI Refine (denoise 0.28–0.38)",
    )
    n_decode2 = g.add_node(
        "VAEDecode",
        pos=[2630, 385],
        size=[360, 75],
        inputs=[("samples", "LATENT", None), ("vae", "VAE", None)],
        outputs=[("IMAGE", "IMAGE")],
        title="Tầng 2: VAE Decode (WAI Final)",
    )
    n_save = g.add_node(
        "SaveImage",
        pos=[2630, 505],
        size=[420, 460],
        inputs=[("images", "IMAGE", None)],
        widgets_values=["WAI_Pose_Expr"],
        title="Lưu ảnh cuối (Chuẩn nét WAI)",
    )
    g.add_node(
        "MarkdownNote",
        pos=[2180, 915],
        size=[420, 370],
        widgets_values=[NOTE_TEXT],
        title="Hướng dẫn 06_WAI (Đổi Pose + Biểu cảm 2 Tầng)",
        color="#222",
        bgcolor="#000",
        is_note=True,
    )

    # Nhóm khung trực quan trên UI ComfyUI
    g.add_group(
        title="TẦNG 1: Đổi Pose + Biểu cảm & Khóa Nhân vật (FLUX.2 Klein 9B Base)",
        bounding=[10, -20, 2100, 1320],
        color="#3f789e",
    )
    g.add_group(
        title="TẦNG 2: Phục hồi 100% Nét vẽ & Màu sắc WAI Illustrious XL",
        bounding=[2150, -20, 940, 1320],
        color="#8A8",
    )

    # Nối dây Tầng 1
    g.connect(n_clip, 0, n_pos1, 0)
    g.connect(n_clip, 0, n_neg1, 0)

    g.connect(n_img1, 0, n_scale1, 0)
    g.connect(n_scale1, 0, n_enc1, 0)
    g.connect(n_vae, 0, n_enc1, 1)

    g.connect(n_img2, 0, n_scale2, 0)
    g.connect(n_scale2, 0, n_enc2, 0)
    g.connect(n_vae, 0, n_enc2, 1)

    g.connect(n_pos1, 0, n_ref1_pos, 0)
    g.connect(n_enc1, 0, n_ref1_pos, 1)
    g.connect(n_neg1, 0, n_ref1_neg, 0)
    g.connect(n_enc1, 0, n_ref1_neg, 1)

    g.connect(n_ref1_pos, 0, n_ref2_pos, 0)
    g.connect(n_enc2, 0, n_ref2_pos, 1)
    g.connect(n_ref1_neg, 0, n_ref2_neg, 0)
    g.connect(n_enc2, 0, n_ref2_neg, 1)

    g.connect(n_ref1_pos, 0, n_sw_pos, 0)
    g.connect(n_ref2_pos, 0, n_sw_pos, 1)
    g.connect(n_toggle, 0, n_sw_pos, 2)

    g.connect(n_ref1_neg, 0, n_sw_neg, 0)
    g.connect(n_ref2_neg, 0, n_sw_neg, 1)
    g.connect(n_toggle, 0, n_sw_neg, 2)

    g.connect(n_scale1, 0, n_size, 0)
    g.connect(n_size, 0, n_latent, 0)
    g.connect(n_size, 1, n_latent, 1)

    g.connect(n_unet, 0, n_guider, 0)
    g.connect(n_sw_pos, 0, n_guider, 1)
    g.connect(n_sw_neg, 0, n_guider, 2)

    g.connect(n_size, 0, n_sched, 0)
    g.connect(n_size, 1, n_sched, 1)

    g.connect(n_noise, 0, n_sample1, 0)
    g.connect(n_guider, 0, n_sample1, 1)
    g.connect(n_sampler_sel, 0, n_sample1, 2)
    g.connect(n_sched, 0, n_sample1, 3)
    g.connect(n_latent, 0, n_sample1, 4)

    g.connect(n_sample1, 0, n_decode1, 0)
    g.connect(n_vae, 0, n_decode1, 1)
    g.connect(n_decode1, 0, n_preview1, 0)

    # Nối dây sang Tầng 2 (WAI Refine)
    g.connect(n_wai_ckpt, 1, n_clip_skip, 0)
    g.connect(n_clip_skip, 0, n_pos2, 0)
    g.connect(n_clip_skip, 0, n_neg2, 0)

    g.connect(n_decode1, 0, n_enc2_wai, 0)
    g.connect(n_wai_ckpt, 2, n_enc2_wai, 1)

    g.connect(n_wai_ckpt, 0, n_ksampler2, 0)
    g.connect(n_pos2, 0, n_ksampler2, 1)
    g.connect(n_neg2, 0, n_ksampler2, 2)
    g.connect(n_enc2_wai, 0, n_ksampler2, 3)

    g.connect(n_ksampler2, 0, n_decode2, 0)
    g.connect(n_wai_ckpt, 2, n_decode2, 1)
    g.connect(n_decode2, 0, n_save, 0)

    return g.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="Xuất workflow UI 2 tầng đổi Pose + Biểu cảm cho WAI")
    parser.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parent
            / "workflows"
            / "06_WAI_Doi_Pose_Va_Bieu_Cam_2Tang.json"
        ),
        help="Đường dẫn file JSON đầu ra.",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    graph = build_wai_pose_2stage_ui()
    out_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported: {out_path} ({len(graph['nodes'])} nodes, {len(graph['links'])} links)")


if __name__ == "__main__":
    main()
