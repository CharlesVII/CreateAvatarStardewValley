#!/usr/bin/env python3
"""Zero-dependency ComfyUI MCP Server (JSON-RPC 2.0 over stdio) and CLI helper."""

import argparse
import json
import mimetypes
import os
from pathlib import Path
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from workflow_step1_hires import build_step1_hires_graph

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
COMFYUI_ROOT = os.environ.get(
    "COMFYUI_ROOT",
    r"D:\ComfyUI\ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable",
)
DEFAULT_OUTPUT_DIR = Path(r"d:\ChaRLEsVI\Generate Art StadrewValley\Output\ComfyUI")
SERVER_INFO = {"name": "comfyui-mcp", "version": "1.0.0"}


def log_err(msg: str) -> None:
    sys.stderr.write(f"[comfyui-mcp] {msg}\n")
    sys.stderr.flush()


def http_json(method: str, path: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    url = f"{COMFYUI_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI HTTP {e.code} on {method} {path}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Cannot reach ComfyUI at {COMFYUI_URL}: {e.reason}") from e


def http_bytes(path: str, timeout: float = 60.0) -> bytes:
    url = f"{COMFYUI_URL}{path}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI HTTP {e.code} on GET {path}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Cannot reach ComfyUI at {COMFYUI_URL}: {e.reason}") from e


def upload_image_file(image_path: str, subfolder: str = "", overwrite: bool = True) -> dict:
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    boundary = f"----AntigravityComfyBoundary{uuid.uuid4().hex}"
    mime_type = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    file_bytes = p.read_bytes()

    parts = []
    if subfolder:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="subfolder"\r\n\r\n'
            f"{subfolder}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
        f"{'true' if overwrite else 'false'}\r\n".encode("utf-8")
    )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{p.name}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        f"{COMFYUI_URL}/upload/image",
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Upload HTTP {e.code}: {err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Cannot reach ComfyUI at {COMFYUI_URL}: {e.reason}") from e


def get_combo_choices(node_name: str, field_name: str) -> list[str]:
    info = http_json("GET", f"/object_info/{urllib.parse.quote(node_name)}")
    node_meta = info.get(node_name, {})
    req_inputs = node_meta.get("input", {}).get("required", {})
    field = req_inputs.get(field_name)
    if not field:
        return []
    first = field[0]
    if isinstance(first, list):
        return [str(x) for x in first]
    if isinstance(first, str) and len(field) > 1 and isinstance(field[1], dict):
        options = field[1].get("options")
        if isinstance(options, list):
            return [str(x) for x in options]
    return []


def resolve_checkpoint(checkpoint: str | None) -> str:
    if checkpoint and checkpoint.strip():
        return checkpoint.strip()
    ckpts = get_combo_choices("CheckpointLoaderSimple", "ckpt_name")
    if not ckpts:
        raise RuntimeError("No checkpoints found in ComfyUI models/checkpoints directory.")
    return ckpts[0]


def normalize_seed(seed: int | None) -> int:
    if seed is None or int(seed) < 0:
        return random.SystemRandom().randint(1, 2**32 - 1)
    return int(seed)


def submit_and_wait(workflow: dict, timeout_sec: float = 180.0) -> tuple[str, dict]:
    client_id = uuid.uuid4().hex
    resp = http_json("POST", "/prompt", {"prompt": workflow, "client_id": client_id}, timeout=30.0)
    if resp.get("node_errors"):
        raise RuntimeError(f"ComfyUI node validation errors: {json.dumps(resp['node_errors'])}")
    prompt_id = resp.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"Unexpected /prompt response: {json.dumps(resp)}")

    deadline = time.monotonic() + float(timeout_sec)
    while time.monotonic() < deadline:
        hist = http_json("GET", f"/history/{urllib.parse.quote(prompt_id)}", timeout=15.0)
        if prompt_id in hist:
            entry = hist[prompt_id]
            status_obj = entry.get("status", {})
            if status_obj.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(status_obj)}")
            if status_obj.get("completed", False) or entry.get("outputs"):
                return prompt_id, entry
        time.sleep(0.6)

    raise TimeoutError(f"Timed out after {timeout_sec}s waiting for ComfyUI prompt_id={prompt_id}")


def download_outputs(
    history_entry: dict,
    save_to_path: str | None = None,
    save_dir: str | None = None,
) -> list[dict]:
    outputs = history_entry.get("outputs", {})
    collected = []
    for node_id, node_out in outputs.items():
        for img_meta in node_out.get("images", []):
            filename = img_meta["filename"]
            subfolder = img_meta.get("subfolder", "")
            img_type = img_meta.get("type", "output")
            qs = urllib.parse.urlencode(
                {"filename": filename, "subfolder": subfolder, "type": img_type}
            )
            raw_bytes = http_bytes(f"/view?{qs}", timeout=60.0)

            if save_to_path and not collected:
                dest = Path(save_to_path)
            else:
                out_root = Path(save_dir) if save_dir else DEFAULT_OUTPUT_DIR
                dest = out_root / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw_bytes)

            collected.append(
                {
                    "node_id": node_id,
                    "comfyui_filename": filename,
                    "subfolder": subfolder,
                    "type": img_type,
                    "saved_path": str(dest),
                    "bytes": len(raw_bytes),
                }
            )
    if not collected:
        raise RuntimeError("Workflow completed but produced no image outputs.")
    return collected


def tool_comfyui_status(_args: dict) -> dict:
    stats = http_json("GET", "/system_stats", timeout=10.0)
    queue = http_json("GET", "/queue", timeout=10.0)
    sys_info = stats.get("system", {})
    devices = []
    for dev in stats.get("devices", []):
        vram_total = dev.get("vram_total", 0)
        vram_free = dev.get("vram_free", 0)
        devices.append(
            {
                "name": dev.get("name"),
                "type": dev.get("type"),
                "index": dev.get("index"),
                "vram_total_mb": round(vram_total / (1024 * 1024), 1) if vram_total else 0,
                "vram_free_mb": round(vram_free / (1024 * 1024), 1) if vram_free else 0,
            }
        )
    return {
        "connected": True,
        "comfyui_url": COMFYUI_URL,
        "comfyui_root": COMFYUI_ROOT,
        "comfyui_version": sys_info.get("comfyui_version"),
        "python_version": sys_info.get("python_version"),
        "pytorch_version": sys_info.get("pytorch_version"),
        "devices": devices,
        "queue_running": len(queue.get("queue_running", [])),
        "queue_pending": len(queue.get("queue_pending", [])),
    }


def tool_comfyui_list_models(_args: dict) -> dict:
    return {
        "checkpoints": get_combo_choices("CheckpointLoaderSimple", "ckpt_name"),
        "loras": get_combo_choices("LoraLoader", "lora_name"),
        "vaes": get_combo_choices("VAELoader", "vae_name"),
        "controlnets": get_combo_choices("ControlNetLoader", "control_net_name"),
        "upscale_models": get_combo_choices("UpscaleModelLoader", "model_name"),
        "samplers": get_combo_choices("KSampler", "sampler_name"),
        "schedulers": get_combo_choices("KSampler", "scheduler"),
    }


def tool_comfyui_upload_image(args: dict) -> dict:
    return upload_image_file(
        image_path=args["image_path"],
        subfolder=args.get("subfolder", ""),
        overwrite=bool(args.get("overwrite", True)),
    )


def tool_comfyui_generate_txt2img(args: dict) -> dict:
    ckpt = resolve_checkpoint(args.get("checkpoint"))
    seed = normalize_seed(args.get("seed"))
    width = int(args.get("width", 512))
    height = int(args.get("height", 512))
    steps = int(args.get("steps", 25))
    cfg = float(args.get("cfg", 7.0))
    sampler_name = args.get("sampler_name", "dpmpp_2m")
    scheduler = args.get("scheduler", "karras")
    clip_skip = int(args.get("clip_skip", -2))
    vae = args.get("vae")
    lora = args.get("lora")
    lora_strength_model = float(args.get("lora_strength_model", 0.8))
    lora_strength_clip = float(args.get("lora_strength_clip", 0.8))
    hires_fix = bool(args.get("hires_fix", True))
    hires_scale = float(args.get("hires_scale", 2.0))
    hires_steps = int(args.get("hires_steps", 15))
    hires_denoise = float(args.get("hires_denoise", 0.40))
    hires_upscale_method = args.get("hires_upscale_method", "lanczos")
    upscale_model = args.get("upscale_model")
    filename_prefix = args.get("filename_prefix", "antigravity_mcp")
    positive = args["positive"]
    negative = args.get("negative", "")
    timeout_sec = float(args.get("timeout_sec", 300))

    workflow = build_step1_hires_graph(
        positive=positive,
        negative=negative,
        checkpoint=ckpt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler_name,
        scheduler=scheduler,
        seed=seed,
        clip_skip=clip_skip,
        vae=vae,
        lora=lora,
        lora_strength_model=lora_strength_model,
        lora_strength_clip=lora_strength_clip,
        hires_fix=hires_fix,
        hires_scale=hires_scale,
        hires_steps=hires_steps,
        hires_denoise=hires_denoise,
        hires_upscale_method=hires_upscale_method,
        upscale_model=upscale_model,
        filename_prefix=filename_prefix,
    )

    prompt_id, entry = submit_and_wait(workflow, timeout_sec=timeout_sec)
    outputs = download_outputs(
        entry,
        save_to_path=args.get("save_to_path"),
        save_dir=args.get("save_dir"),
    )
    return {
        "prompt_id": prompt_id,
        "seed": seed,
        "checkpoint": ckpt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "clip_skip": clip_skip,
        "hires_fix": hires_fix,
        "hires_scale": hires_scale if hires_fix else 1.0,
        "hires_steps": hires_steps if hires_fix else 0,
        "hires_denoise": hires_denoise if hires_fix else 0.0,
        "comfyui_filename": outputs[0]["comfyui_filename"],
        "saved_paths": [o["saved_path"] for o in outputs],
        "outputs": outputs,
    }


def tool_comfyui_generate_img2img(args: dict) -> dict:
    ckpt = resolve_checkpoint(args.get("checkpoint"))
    seed = normalize_seed(args.get("seed"))
    steps = int(args.get("steps", 25))
    cfg = float(args.get("cfg", 7.0))
    denoise = float(args.get("denoise", 0.65))
    sampler_name = args.get("sampler_name", "euler")
    scheduler = args.get("scheduler", "normal")
    filename_prefix = args.get("filename_prefix", "antigravity_mcp_i2i")
    positive = args["positive"]
    negative = args.get("negative", "")
    timeout_sec = float(args.get("timeout_sec", 180))

    uploaded = upload_image_file(args["input_image_path"], subfolder="", overwrite=True)
    comfy_image_ref = (
        f"{uploaded['subfolder']}/{uploaded['name']}"
        if uploaded.get("subfolder")
        else uploaded["name"]
    )

    workflow = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive, "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative, "clip": ["1", 1]},
        },
        "4": {
            "class_type": "LoadImage",
            "inputs": {"image": comfy_image_ref},
        },
        "5": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["4", 0], "vae": ["1", 2]},
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": denoise,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["5", 0],
            },
        },
        "7": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
        },
        "8": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": filename_prefix, "images": ["7", 0]},
        },
    }

    prompt_id, entry = submit_and_wait(workflow, timeout_sec=timeout_sec)
    outputs = download_outputs(
        entry,
        save_to_path=args.get("save_to_path"),
        save_dir=args.get("save_dir"),
    )
    return {
        "prompt_id": prompt_id,
        "seed": seed,
        "checkpoint": ckpt,
        "denoise": denoise,
        "uploaded_image": comfy_image_ref,
        "comfyui_filename": outputs[0]["comfyui_filename"],
        "saved_paths": [o["saved_path"] for o in outputs],
        "outputs": outputs,
    }


def tool_comfyui_run_workflow(args: dict) -> dict:
    wf_arg = args["workflow"]
    if isinstance(wf_arg, str):
        p = Path(wf_arg)
        if p.is_file():
            workflow = json.loads(p.read_text(encoding="utf-8"))
        else:
            workflow = json.loads(wf_arg)
    elif isinstance(wf_arg, dict):
        workflow = wf_arg
    else:
        raise ValueError("'workflow' must be a JSON object or path to a workflow API JSON file.")

    timeout_sec = float(args.get("timeout_sec", 300))
    prompt_id, entry = submit_and_wait(workflow, timeout_sec=timeout_sec)
    outputs = download_outputs(entry, save_dir=args.get("save_dir"))
    return {
        "prompt_id": prompt_id,
        "saved_paths": [o["saved_path"] for o in outputs],
        "outputs": outputs,
    }


TOOLS = [
    {
        "name": "comfyui_status",
        "description": "Check live ComfyUI server status, GPU/VRAM stats, version, and queue state.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "comfyui_list_models",
        "description": "List installed checkpoints, LoRAs, VAEs, ControlNets, samplers, and schedulers in ComfyUI.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "comfyui_upload_image",
        "description": "Upload a local image into ComfyUI's input directory for LoadImage / img2img / IP-Adapter nodes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Absolute local file path of the image to upload."},
                "subfolder": {"type": "string", "description": "Optional ComfyUI input subfolder.", "default": ""},
                "overwrite": {"type": "boolean", "description": "Overwrite existing file with same name.", "default": True},
            },
            "required": ["image_path"],
        },
    },
    {
        "name": "comfyui_generate_txt2img",
        "description": "Generate an image with ComfyUI Step 1 pipeline (Clip Skip -2, dpmpp_2m/karras, optional LoRA/VAE, and 2-pass Hires.fix) and return saved PNG path(s).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "positive": {"type": "string", "description": "Positive prompt text."},
                "negative": {"type": "string", "description": "Negative prompt text.", "default": ""},
                "checkpoint": {"type": "string", "description": "Checkpoint filename; defaults to first installed checkpoint."},
                "width": {"type": "integer", "description": "Pass 1 image width in pixels.", "default": 512},
                "height": {"type": "integer", "description": "Pass 1 image height in pixels.", "default": 512},
                "steps": {"type": "integer", "description": "Pass 1 sampling steps.", "default": 25},
                "cfg": {"type": "number", "description": "CFG guidance scale.", "default": 7.0},
                "sampler_name": {"type": "string", "description": "Sampler name.", "default": "dpmpp_2m"},
                "scheduler": {"type": "string", "description": "Scheduler name.", "default": "karras"},
                "clip_skip": {"type": "integer", "description": "CLIP last layer (-2 recommended for SD1.5 portraits).", "default": -2},
                "vae": {"type": "string", "description": "Optional external VAE filename in models/vae."},
                "lora": {"type": "string", "description": "Optional LoRA filename in models/loras."},
                "lora_strength_model": {"type": "number", "description": "LoRA model strength.", "default": 0.8},
                "lora_strength_clip": {"type": "number", "description": "LoRA CLIP strength.", "default": 0.8},
                "hires_fix": {"type": "boolean", "description": "Enable 2-pass Hires.fix upscale + refine.", "default": True},
                "hires_scale": {"type": "number", "description": "Hires.fix scale factor.", "default": 2.0},
                "hires_steps": {"type": "integer", "description": "Pass 2 Hires.fix sampling steps.", "default": 15},
                "hires_denoise": {"type": "number", "description": "Pass 2 denoise strength (0.30-0.45 recommended).", "default": 0.40},
                "hires_upscale_method": {"type": "string", "description": "ImageScale / ImageScaleBy method.", "default": "lanczos"},
                "upscale_model": {"type": "string", "description": "Optional upscale model in models/upscale_models."},
                "seed": {"type": "integer", "description": "Seed (-1 or omitted for random).", "default": -1},
                "filename_prefix": {"type": "string", "description": "ComfyUI output filename prefix.", "default": "antigravity_mcp"},
                "save_to_path": {"type": "string", "description": "Optional exact local path to save the output PNG."},
                "save_dir": {"type": "string", "description": "Optional local directory if save_to_path is omitted."},
                "timeout_sec": {"type": "number", "description": "Max wait time in seconds.", "default": 300},
            },
            "required": ["positive"],
        },
    },
    {
        "name": "comfyui_generate_img2img",
        "description": "Upload a local reference image, run ComfyUI img2img, download the PNG, and return saved file path(s).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_image_path": {"type": "string", "description": "Local path to reference/input image."},
                "positive": {"type": "string", "description": "Positive prompt text."},
                "negative": {"type": "string", "description": "Negative prompt text.", "default": ""},
                "checkpoint": {"type": "string", "description": "Checkpoint filename; defaults to first installed checkpoint."},
                "denoise": {"type": "number", "description": "Denoising strength (0.0 to 1.0).", "default": 0.65},
                "steps": {"type": "integer", "description": "Sampling steps.", "default": 25},
                "cfg": {"type": "number", "description": "CFG guidance scale.", "default": 7.0},
                "sampler_name": {"type": "string", "description": "Sampler name.", "default": "euler"},
                "scheduler": {"type": "string", "description": "Scheduler name.", "default": "normal"},
                "seed": {"type": "integer", "description": "Seed (-1 or omitted for random).", "default": -1},
                "filename_prefix": {"type": "string", "description": "ComfyUI output filename prefix.", "default": "antigravity_mcp_i2i"},
                "save_to_path": {"type": "string", "description": "Optional exact local path to save the output PNG."},
                "save_dir": {"type": "string", "description": "Optional local directory if save_to_path is omitted."},
                "timeout_sec": {"type": "number", "description": "Max wait time in seconds.", "default": 180},
            },
            "required": ["input_image_path", "positive"],
        },
    },
    {
        "name": "comfyui_run_workflow",
        "description": "Execute a raw ComfyUI API workflow JSON (object or .json file path) and download all output images.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workflow": {"description": "ComfyUI API prompt dict or local path to a workflow API JSON file."},
                "save_dir": {"type": "string", "description": "Directory to save downloaded image outputs."},
                "timeout_sec": {"type": "number", "description": "Max wait time in seconds.", "default": 300},
            },
            "required": ["workflow"],
        },
    },
]

TOOL_HANDLERS = {
    "comfyui_status": tool_comfyui_status,
    "comfyui_list_models": tool_comfyui_list_models,
    "comfyui_upload_image": tool_comfyui_upload_image,
    "comfyui_generate_txt2img": tool_comfyui_generate_txt2img,
    "comfyui_generate_img2img": tool_comfyui_generate_img2img,
    "comfyui_run_workflow": tool_comfyui_run_workflow,
}


def send_rpc(msg: dict) -> None:
    line = json.dumps(msg, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def handle_rpc_request(req: dict) -> None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    # Notifications have no id and expect no reply
    if req_id is None:
        return

    try:
        if method == "initialize":
            client_proto = params.get("protocolVersion") or "2024-11-05"
            result = {
                "protocolVersion": client_proto,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
            send_rpc({"jsonrpc": "2.0", "id": req_id, "result": result})
        elif method == "ping":
            send_rpc({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            send_rpc({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            handler = TOOL_HANDLERS.get(name)
            if handler is None:
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                    }
                )
                return
            try:
                out = handler(arguments)
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(out, indent=2, ensure_ascii=False)}],
                            "isError": False,
                        },
                    }
                )
            except Exception as tool_exc:
                send_rpc(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": str(tool_exc)}],
                            "isError": True,
                        },
                    }
                )
        else:
            send_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )
    except Exception as exc:
        send_rpc(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }
        )


def run_stdio_server() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            log_err(f"Invalid JSON input: {exc}")
            continue
        if isinstance(msg, dict):
            handle_rpc_request(msg)


def run_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="ComfyUI CLI helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("list-models")

    p_up = sub.add_parser("upload")
    p_up.add_argument("image_path")
    p_up.add_argument("--subfolder", default="")

    p_t2i = sub.add_parser("txt2img")
    p_t2i.add_argument("--positive", required=True)
    p_t2i.add_argument("--negative", default="")
    p_t2i.add_argument("--checkpoint", default=None)
    p_t2i.add_argument("--width", type=int, default=512)
    p_t2i.add_argument("--height", type=int, default=512)
    p_t2i.add_argument("--steps", type=int, default=25)
    p_t2i.add_argument("--cfg", type=float, default=7.0)
    p_t2i.add_argument("--sampler", default="dpmpp_2m")
    p_t2i.add_argument("--scheduler", default="karras")
    p_t2i.add_argument("--clip-skip", type=int, default=-2)
    p_t2i.add_argument("--vae", default=None)
    p_t2i.add_argument("--lora", default=None)
    p_t2i.add_argument("--no-hires", action="store_true")
    p_t2i.add_argument("--hires-scale", type=float, default=2.0)
    p_t2i.add_argument("--hires-steps", type=int, default=15)
    p_t2i.add_argument("--hires-denoise", type=float, default=0.40)
    p_t2i.add_argument("--upscale-model", default=None)
    p_t2i.add_argument("--seed", type=int, default=-1)
    p_t2i.add_argument("--save", default=None)

    p_i2i = sub.add_parser("img2img")
    p_i2i.add_argument("--input", required=True)
    p_i2i.add_argument("--positive", required=True)
    p_i2i.add_argument("--negative", default="")
    p_i2i.add_argument("--checkpoint", default=None)
    p_i2i.add_argument("--denoise", type=float, default=0.65)
    p_i2i.add_argument("--steps", type=int, default=25)
    p_i2i.add_argument("--cfg", type=float, default=7.0)
    p_i2i.add_argument("--sampler", default="euler")
    p_i2i.add_argument("--scheduler", default="normal")
    p_i2i.add_argument("--seed", type=int, default=-1)
    p_i2i.add_argument("--save", default=None)

    p_wf = sub.add_parser("workflow")
    p_wf.add_argument("workflow_json")
    p_wf.add_argument("--save-dir", default=None)

    ns = parser.parse_args(argv)
    if ns.cmd == "status":
        res = tool_comfyui_status({})
    elif ns.cmd == "list-models":
        res = tool_comfyui_list_models({})
    elif ns.cmd == "upload":
        res = tool_comfyui_upload_image({"image_path": ns.image_path, "subfolder": ns.subfolder})
    elif ns.cmd == "txt2img":
        res = tool_comfyui_generate_txt2img(
            {
                "positive": ns.positive,
                "negative": ns.negative,
                "checkpoint": ns.checkpoint,
                "width": ns.width,
                "height": ns.height,
                "steps": ns.steps,
                "cfg": ns.cfg,
                "sampler_name": ns.sampler,
                "scheduler": ns.scheduler,
                "clip_skip": ns.clip_skip,
                "vae": ns.vae,
                "lora": ns.lora,
                "hires_fix": not ns.no_hires,
                "hires_scale": ns.hires_scale,
                "hires_steps": ns.hires_steps,
                "hires_denoise": ns.hires_denoise,
                "upscale_model": ns.upscale_model,
                "seed": ns.seed,
                "save_to_path": ns.save,
            }
        )
    elif ns.cmd == "img2img":
        res = tool_comfyui_generate_img2img(
            {
                "input_image_path": ns.input,
                "positive": ns.positive,
                "negative": ns.negative,
                "checkpoint": ns.checkpoint,
                "denoise": ns.denoise,
                "steps": ns.steps,
                "cfg": ns.cfg,
                "sampler_name": ns.sampler,
                "scheduler": ns.scheduler,
                "seed": ns.seed,
                "save_to_path": ns.save,
            }
        )
    elif ns.cmd == "workflow":
        res = tool_comfyui_run_workflow({"workflow": ns.workflow_json, "save_dir": ns.save_dir})
    else:
        raise RuntimeError(f"Unsupported CLI command: {ns.cmd}")

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        sys.exit(run_cli(sys.argv[2:]))
    run_stdio_server()
