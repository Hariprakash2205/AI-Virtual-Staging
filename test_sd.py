from diffusers import StableDiffusionPipeline # type: ignore
import torch # type: ignore

model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
pipe = pipe.to("cpu")  # Use CPU since MPS is not available

prompt = "A minimalist Scandinavian living room"
image = pipe(prompt).images[0]
image.save("test_room.png")
print("Image saved as test_room.png")
