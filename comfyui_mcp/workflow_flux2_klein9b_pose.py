#!/usr/bin/env python3
"""Trình xuất Workflow UI kéo-thả cho ComfyUI: Đổi Pose + Biểu cảm bằng FLUX.2 Klein 9B Base.

Xuất file:
  tools/comfyui_mcp/workflows/05_Flux2_Klein9B_Doi_Pose_Va_Bieu_Cam.json

Đặc điểm:
- Dùng 100% node native có sẵn trong ComfyUI 0.47.0 (không cần custom node ngoài).
- Chạy bản FLUX.2 Klein 9B Base ở mức Full Steps (24 steps, CFG 4.5) để ưu tiên tối đa
  độ sắc nét, kết cấu da/vải và giữ nguyên nhân vật + phụ kiện + trang phục.
- Có sẵn nút gạt `Dùng Ảnh 2 làm Pose mẫu? (false = 1 ảnh)` bằng `PrimitiveBoolean` +
  `ComfySwitchNode`:
    * `false`: Dùng 1 ảnh gốc + lệnh chữ mô tả Pose & Biểu cảm mới.
    * `true` : Ghép thêm Ảnh 2 làm ảnh mẫu Pose / Depth để ép đúng dáng tay và góc đầu.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import uuid

DEFAULT_POSITIVE_PROMPT = (
    "Keep the exact same young Korean woman from image 1 with identical face, fair porcelain skin, "
    "vivid emerald-green eyes, wavy lilac-violet half-up hair with the muted teal satin ribbon bow, "
    "black velvet choker with purple amethyst pendant, open dark indigo washed denim vest over "
    "charcoal ribbed crop tank top, olive-charcoal cargo pants with dark leather belt and silver "
    "waist chain, same soft commercial studio lighting, same three-quarter vertical camera framing, "
    "and pure seamless solid white background. Change her pose and expression: she tilts her head "
    "slightly with both hands gently raised near her collarbone in an excited pose, beaming with "
    "a bright cheerful open-mouth laughing smile and happy sparkling eyes looking directly at the camera."
)

NOTE_TEXT = """## Hướng dẫn FLUX.2 Klein 9B Base (Đổi Pose + Biểu cảm)

### 1. 3 file model cần chép vào `ComfyUI\\models\\`
- **`diffusion_models\\`**: `flux-2-klein-base-9b-fp8.safetensors` *(~9.5 GB)*
- **`text_encoders\\`**: `qwen_3_8b_fp8mixed.safetensors` *(~8.07 GB)*
- **`vae\\`**: `full_encoder_small_decoder.safetensors` *(~238 MB)*

*(Nhớ bấm **`R`** trên bàn phím trong ComfyUI sau khi chép file để làm mới danh sách model.)*

### 2. Hai chế độ chạy (gạt tại node `Dùng Ảnh 2 làm Pose mẫu?`)
- **`false` (Mặc định — 1 Ảnh + Prompt):**
  Nạp ảnh Abigail chuẩn vào **`Ảnh 1: Nhân vật gốc`** rồi đổi phần cuối của **`Positive Prompt`** (giữ nguyên phần mô tả khóa trang phục/mặt/nền trắng ở đầu, chỉ thay câu mô tả pose & biểu cảm).
- **`true` (2 Ảnh — Khóa Pose theo Ảnh 2):**
  Nạp ảnh dáng mẫu (ảnh thật hoặc bản đồ Depth / DWPose nền đen) vào **`Ảnh 2: Dáng Pose/Depth mẫu`**, rồi viết prompt kiểu:
  `Adopt the exact pose from image 2 while keeping the exact person, face, hair, and outfit from image 1...`

### 3. Thông số chất lượng cao (Full Steps)
- **`Steps`**: `24 – 28` | **`CFG`**: `4.0 – 5.0` *(mặc định `4.5`)* | **Negative**: để trống `""`
- **`KSamplerSelect`**: `euler` *(ổn định)* | `res_multistep` *(nét vải/mắt)* | `er_sde` *(da thật)*
- **Mẹo Stardew Valley `2×5`**: Luôn giữ nguyên góc camera chính diện, khoảng cách nhân vật và nền trắng thuần khiết để các ô không bị giật khung hình trong game.
"""


class UIGraphBuilder:
    """Bộ dựng LiteGraph UI JSON an toàn, tự động đồng bộ node ID và link ID hai chiều."""

    def __init__(self, scale: float = 0.65) -> None:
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


def build_flux2_klein9b_pose_ui() -> dict:
    """Dựng đồ thị UI ComfyUI cho FLUX.2 Klein 9B Base đổi Pose + Biểu cảm (28 nodes)."""
    g = UIGraphBuilder()

    # Cột 1 (x=40): Loaders & Toggle chế độ 1 ảnh / 2 ảnh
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

    # Cột 2 (x=470): Ảnh tham chiếu + Prompts
    n_img1 = g.add_node(
        "LoadImage",
        pos=[470, 40],
        size=[380, 340],
        outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
        widgets_values=["Krea2_Abigail_00020_.png", "image"],
        title="Ảnh 1: Nhân vật gốc (Abigail)",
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
    n_pos = g.add_node(
        "CLIPTextEncode",
        pos=[470, 820],
        size=[380, 230],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[DEFAULT_POSITIVE_PROMPT],
        title="Positive Prompt (Đổi Pose + Biểu cảm)",
        color="#232",
        bgcolor="#353",
    )
    n_neg = g.add_node(
        "CLIPTextEncode",
        pos=[470, 1090],
        size=[380, 110],
        inputs=[("clip", "CLIP", None)],
        outputs=[("CONDITIONING", "CONDITIONING")],
        widgets_values=[""],
        title="Negative Prompt (Để trống theo chuẩn Base)",
        color="#322",
        bgcolor="#533",
    )

    # Cột 3 (x=910): Chuẩn hóa kích thước ảnh, VAE Encode, ReferenceLatent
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

    # Cột 4 (x=1290): Switch 1/2 ảnh, Kích thước latent, Guider & Scheduler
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
        title="CFG Guider (Base 9B: 4.0–5.0)",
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
        title="Flux2Scheduler (Chất lượng cao: 24–28 steps)",
    )
    n_sampler_sel = g.add_node(
        "KSamplerSelect",
        pos=[1290, 1005],
        size=[330, 75],
        outputs=[("SAMPLER", "SAMPLER")],
        widgets_values=["euler"],
        title="Chọn Sampler (euler / res_multistep)",
    )
    n_noise = g.add_node(
        "RandomNoise",
        pos=[1290, 1120],
        size=[330, 95],
        outputs=[("NOISE", "NOISE")],
        widgets_values=[42, "randomize"],
        title="Random Noise (Seed)",
    )

    # Cột 5 (x=1690): SamplerCustomAdvanced, Decode, Save & Hướng dẫn
    n_sample = g.add_node(
        "SamplerCustomAdvanced",
        pos=[1690, 40],
        size=[320, 155],
        inputs=[
            ("noise", "NOISE", None),
            ("guider", "GUIDER", None),
            ("sampler", "SAMPLER", None),
            ("sigmas", "SIGMAS", None),
            ("latent_image", "LATENT", None),
        ],
        outputs=[("output", "LATENT"), ("denoised_output", "LATENT")],
        title="SamplerCustomAdvanced (FLUX.2 Klein 9B)",
    )
    n_decode = g.add_node(
        "VAEDecode",
        pos=[1690, 235],
        size=[320, 75],
        inputs=[("samples", "LATENT", None), ("vae", "VAE", None)],
        outputs=[("IMAGE", "IMAGE")],
    )
    n_save = g.add_node(
        "SaveImage",
        pos=[1690, 350],
        size=[420, 460],
        inputs=[("images", "IMAGE", None)],
        widgets_values=["Flux2_Klein9B_Abigail"],
    )
    g.add_node(
        "MarkdownNote",
        pos=[1690, 845],
        size=[460, 420],
        widgets_values=[NOTE_TEXT],
        title="Hướng dẫn FLUX.2 Klein 9B Base (Đổi Pose + Biểu cảm)",
        color="#222",
        bgcolor="#000",
        is_note=True,
    )

    # Nối dây
    g.connect(n_clip, 0, n_pos, 0)
    g.connect(n_clip, 0, n_neg, 0)

    g.connect(n_img1, 0, n_scale1, 0)
    g.connect(n_scale1, 0, n_enc1, 0)
    g.connect(n_vae, 0, n_enc1, 1)

    g.connect(n_img2, 0, n_scale2, 0)
    g.connect(n_scale2, 0, n_enc2, 0)
    g.connect(n_vae, 0, n_enc2, 1)

    g.connect(n_pos, 0, n_ref1_pos, 0)
    g.connect(n_enc1, 0, n_ref1_pos, 1)
    g.connect(n_neg, 0, n_ref1_neg, 0)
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

    g.connect(n_noise, 0, n_sample, 0)
    g.connect(n_guider, 0, n_sample, 1)
    g.connect(n_sampler_sel, 0, n_sample, 2)
    g.connect(n_sched, 0, n_sample, 3)
    g.connect(n_latent, 0, n_sample, 4)

    g.connect(n_sample, 0, n_decode, 0)
    g.connect(n_vae, 0, n_decode, 1)
    g.connect(n_decode, 0, n_save, 0)

    return g.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="Xuất workflow UI FLUX.2 Klein 9B Base đổi Pose + Biểu cảm")
    parser.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parent
            / "workflows"
            / "05_Flux2_Klein9B_Doi_Pose_Va_Bieu_Cam.json"
        ),
        help="Đường dẫn file JSON đầu ra.",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    graph = build_flux2_klein9b_pose_ui()
    out_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported: {out_path} ({len(graph['nodes'])} nodes, {len(graph['links'])} links)")


if __name__ == "__main__":
    main()
