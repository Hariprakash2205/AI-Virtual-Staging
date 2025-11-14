from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from io import BytesIO
import base64
from PIL import Image
import torch
from diffusers import StableDiffusionPipeline
import os

# -------------------------
# FastAPI app setup
# -------------------------
app = FastAPI(title="AI Virtual Staging - Prompt Image Generator (CPU Mode)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to ["http://localhost:3000"] for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Device setup (CPU only)
# -------------------------
device = "cpu"
torch.set_default_device("cpu")
torch.set_grad_enabled(False)
print(f"[INFO] Using device: {device}")

# -------------------------
# Load Realistic Vision Model (CPU)
# -------------------------
print("[INFO] Loading Realistic Vision V5.1 model on CPU...")
pipe = StableDiffusionPipeline.from_pretrained(
    "SG161222/Realistic_Vision_V5.1_noVAE",
    torch_dtype=torch.float32,   # Keep float32 for stability on CPU
).to(device)

# Optimize for CPU
pipe.enable_attention_slicing("max")
pipe.enable_vae_slicing()
pipe.enable_vae_tiling()

# -------------------------
# Utility: Convert PIL → Base64
# -------------------------
def pil_to_base64(img: Image.Image) -> str:
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# -------------------------
# Endpoint: Generate Image from Prompt
# -------------------------
@app.post("/generate")
async def generate_image(
    prompt: str = Form(...),
    negative: str = Form("blurry, low quality, distorted, text, watermark, bad lighting"),
    steps: int = Form(20),
    guidance: float = Form(7.5),
    height: int = Form(384),
    width: int = Form(384),
):
    """
    Generate a realistic AI image based purely on a text prompt (CPU Mode).
    """
    try:
        print(f"\n[INFO] 🖼 Generating image for prompt: '{prompt}'")

        # Run image generation on CPU
        with torch.inference_mode():
            result = pipe(
                prompt=prompt,
                negative_prompt=negative,
                num_inference_steps=steps,
                guidance_scale=guidance,
                height=height,
                width=width,
            )

        out_image = result.images[0]
        encoded_img = pil_to_base64(out_image)

        print("[SUCCESS] ✅ Image generated successfully (CPU).")
        return {"image": encoded_img, "prompt": prompt}

    except Exception as e:
        print(f"[ERROR /generate] {str(e)}")
        return {"error": str(e)}

