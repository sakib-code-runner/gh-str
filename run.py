# run.py - FINAL - r=32 - 1024x512 - float16 + cuda
from diffusers import StableDiffusionPipeline
import torch

print("Anime AI chalu hocche... anime-core diye - r=32")

pipe = StableDiffusionPipeline.from_pretrained(
    "stablediffusionapi/anything-v5",
    torch_dtype=torch.float16
)
pipe.load_lora_weights("anime-core")
pipe.to("cuda")

prompt = "cute anime girl"
image = pipe(prompt, width=1024, height=512, num_inference_steps=30, guidance_scale=7.5).images[0]
image.save("anime.png")
print("Hoye gese! anime.png dekho!")
