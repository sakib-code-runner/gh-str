# test.py - FINAL - CLEAN - r=32 - 1024x512 - float16 + cuda
from diffusers import StableDiffusionPipeline
import torch, random, string

print("Power Test Suru hocche... anime-core diye - r=32 - 1024x512")

pipe = StableDiffusionPipeline.from_pretrained(
    "stablediffusionapi/anything-v5",
    torch_dtype=torch.float16
)
pipe.load_lora_weights("anime-core")
pipe.to("cuda")

prompts = [
    "cute anime girl",
    "cute anime girl, smiling",
    "cute anime girl, long black hair",
    "cute anime girl, white dress"
]

# FIX: while True bad diye for loop dilam - 100 ta banay thambe, disk full hobe na
for i in range(100):
    prompt = random.choice(prompts)
    filename = ''.join(random.choices(string.ascii_letters + string.digits, k=5)) + ".png"
    print(f"Banacche {i+1}/100 - {filename} - {prompt}")
    image = pipe(
        prompt,
        width=1024,
        height=512,
        num_inference_steps=30,
        guidance_scale=7.5
    ).images[0]
    image.save(filename)

print("Hoye gese! Total 100 ta banaise!")
