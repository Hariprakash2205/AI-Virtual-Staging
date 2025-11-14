# controlnet_test.py — Fixed: avoids meta-tensor CPU copy errors by recreating pipeline for retries
import argparse
import sys
import os
import numpy as np
from PIL import Image
import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionControlNetPipeline,
    StableDiffusionUpscalePipeline,
    ControlNetModel,
)
from diffusers.utils import load_image
import cv2

# -------------------------
# CLI ARGUMENTS
# -------------------------
parser = argparse.ArgumentParser(description="ControlNet Prompt Runner (Fixed)")
parser.add_argument("--model", type=str, default="runwayml/stable-diffusion-v1-5")
parser.add_argument("--negative", type=str, default="blurry, low quality, distorted, text, watermark")
parser.add_argument("--height", type=int, default=512)
parser.add_argument("--width", type=int, default=512)
parser.add_argument("--steps", type=int, default=15)
parser.add_argument("--guidance", type=float, default=4.0)
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--image", type=str, default="")
parser.add_argument("--canny_low", type=int, default=100)
parser.add_argument("--canny_high", type=int, default=200)
parser.add_argument("--control-scale", type=float, default=0.5)
parser.add_argument("--upscale", action="store_true")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--enable-safety", action="store_true")
args = parser.parse_args()

# -------------------------
# PROMPT
# -------------------------
prompt = input("👉 Enter your prompt: ").strip()
if not prompt:
    prompt = "A futuristic living room with neon lights, cinematic view"

# -------------------------
# DEVICE SELECTION
# -------------------------
use_mps = torch.backends.mps.is_available() and not args.cpu
initial_device = "mps" if use_mps else "cpu"
print(f"[INFO] initial device={initial_device} | model={args.model}")
torch.set_default_dtype(torch.float32)

# -------------------------
# PIPELINE LOADER (helper)
# -------------------------
def load_pipeline_on_device(model_name: str, use_control: bool, device: str):
    """Load a fresh pipeline, move its submodules fully to device and apply memory optimizations."""
    if use_control:
        print(f"[INFO] Loading ControlNet + base model on {device} ...")
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/sd-controlnet-canny",
            torch_dtype=torch.float32,
        )
        pipe_local = StableDiffusionControlNetPipeline.from_pretrained(
            model_name,
            controlnet=controlnet,
            torch_dtype=torch.float32,
        )
    else:
        print(f"[INFO] Loading Stable Diffusion pipeline on {device} ...")
        pipe_local = StableDiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
        )

    # Move base pipeline to device and force submodules to materialize (avoids meta-tensor errors)
    pipe_local = pipe_local.to(device, torch.float32)
    try:
        pipe_local.unet.to(device)
    except Exception:
        pass
    try:
        pipe_local.vae.to(device)
    except Exception:
        pass
    try:
        pipe_local.text_encoder.to(device)
    except Exception:
        pass

    # Memory optimizations
    try: pipe_local.enable_attention_slicing()
    except: pass
    try: pipe_local.enable_vae_slicing()
    except: pass
    try: pipe_local.enable_vae_tiling()
    except: pass

    # Only enable sequential CPU offload if NOT using MPS
    if device != "mps":
        try:
            pipe_local.enable_sequential_cpu_offload()
            print("[INFO] Sequential CPU offload enabled on device:", device)
        except: pass
    else:
        print("[INFO] Skipping sequential CPU offload on MPS.")

    # Safety checker handling
    if not args.enable_safety:
        try:
            if hasattr(pipe_local, "safety_checker"):
                pipe_local.safety_checker = None
        except: pass

    # clear small caches for MPS
    if device == "mps":
        try: torch.mps.empty_cache()
        except: pass

    return pipe_local

# -------------------------
# Prepare control image (if any)
# -------------------------
control_image = None
if args.image:
    if not os.path.exists(args.image):
        print("[ERROR] Control image not found:", args.image)
        sys.exit(1)
    print("[INFO] Preparing control image...")
    base = load_image(args.image).convert("RGB").resize((args.width, args.height))
    edges = cv2.Canny(np.array(base.convert("L")), args.canny_low, args.canny_high)
    control_image = Image.fromarray(edges)
    control_image.save("edges_preview.png")
    print("🖼 Saved edges_preview.png")

# -------------------------
# Load initial pipeline ONCE (for the initial_device)
# -------------------------
pipe = load_pipeline_on_device(args.model, use_control=bool(args.image), device=initial_device)

# -------------------------
# Generator (CPU-only generator to avoid CUDA device issues)
# -------------------------
if args.seed is not None:
    generator = torch.Generator().manual_seed(args.seed)
else:
    generator = torch.Generator()

# -------------------------
# Build kwargs
# -------------------------
def build_kwargs():
    kw = {
        "prompt": prompt,
        "negative_prompt": args.negative,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance,
        "height": args.height,
        "width": args.width,
        "generator": generator,
    }
    if control_image:
        kw["image"] = control_image
        kw["controlnet_conditioning_scale"] = args.control_scale
    return kw

# -------------------------
# Run helper that uses a given pipeline object (no .to switching on same pipe)
# -------------------------
def run_with_pipeline(pipeline_obj, device_name: str):
    """Run generation using the provided pipeline object (already on desired device)."""
    try:
        print(f"[INFO] Running generation on {device_name} ...")
        if device_name == "mps":
            try: torch.mps.empty_cache()
            except: pass
        with torch.inference_mode():
            res = pipeline_obj(**build_kwargs())
        img = res.images[0]
        img.save("controlnet_output.png")
        print("✅ Saved: controlnet_output.png")
        return True
    except RuntimeError as e:
        emsg = str(e).lower()
        print("[ERROR] RuntimeError during generation:", e)
        if "out of memory" in emsg or "mps backend out of memory" in emsg or "cannot allocate" in emsg:
            print("[WARN] Detected OOM on", device_name)
            return False
        return False
    except Exception as e:
        print("[ERROR] Unexpected error during generation:", e)
        return False

# -------------------------
# First attempt: use the initial pipeline (already on initial_device)
# -------------------------
success = run_with_pipeline(pipe, initial_device)

# -------------------------
# If initial was MPS and failed, create a fresh CPU pipeline and retry (avoids meta-tensor errors)
# -------------------------
if not success and initial_device == "mps":
    print("[INFO] Initial MPS run failed. Creating a fresh CPU pipeline and retrying (this is slower).")
    cpu_pipe = load_pipeline_on_device(args.model, use_control=bool(args.image), device="cpu")
    success = run_with_pipeline(cpu_pipe, "cpu")
    if not success:
        print("[ERROR] Retry on CPU failed.")
        sys.exit(1)

# If initial device was CPU and it failed, we can try a fresh CPU pipeline (rare)
if not success and initial_device == "cpu":
    print("[INFO] Recreating CPU pipeline and retrying (to avoid meta tensors)...")
    cpu_pipe = load_pipeline_on_device(args.model, use_control=bool(args.image), device="cpu")
    success = run_with_pipeline(cpu_pipe, "cpu")
    if not success:
        print("[ERROR] CPU retry failed.")
        sys.exit(1)

if not success:
    print("[ERROR] Generation failed on all attempts.")
    sys.exit(1)

# -------------------------
# Optional Upscaler
# -------------------------
if args.upscale:
    try:
        print("[INFO] Running x4 upscaler...")
        upscaler = StableDiffusionUpscalePipeline.from_pretrained(
            "stabilityai/stable-diffusion-x4-upscaler",
            torch_dtype=torch.float32,
        )
        # Put upscaler on the same device as the image generation succeeded on (we used 'pipe' or cpu_pipe)
        # For simplicity, run upscaler on CPU to avoid memory issues
        upscaler = upscaler.to("cpu")
        with torch.inference_mode():
            upscaled = upscaler(prompt=prompt, image=Image.open("controlnet_output.png")).images[0]
        upscaled.save("controlnet_output_upscaled.png")
        print("✅ Saved: controlnet_output_upscaled.png")
    except Exception as e:
        print("[ERROR] Upscaler failed:", e)

print("[INFO] Done.")
