# test.py - anime-core diye, Tomar Logic - FINAL - r=32 - 1024x512 - float16 + cuda
from diffusers import StableDiffusionPipeline
import torch, random, string, time
import psutil

print("Power Test Suru hocche... anime-core diye - r=32 - 1024x512 - float16 + cuda")
while True:
    cpu = psutil.cpu_percent(interval=1)
    print(f"CPU: {cpu}%")
    if cpu < 50:
        print("CPU 50% er niche, START!")
        break
    time.sleep(5)

# FIX 1: float32 + cpu bad diye float16 + cuda korlam - Tomar vai er moto
# Ekhon 1 ta chobi te 10-15 min na, 10-20 sec lagbe
pipe = StableDiffusionPipeline.from_pretrained(
    "stablediffusionapi/anything-v5",
    torch_dtype=torch.float16
)
pipe.load_lora_weights("anime-core")
pipe.to("cuda")

# Sob prompt e cute anime girl - Training er sathe mil
prompts = [
    "cute anime girl",
    "cute anime girl, smiling",
    "cute anime girl, long black hair",
    "cute anime girl, white dress"
]
count = 1
try:
    while True:
        prompt = random.choice(prompts)
        filename = ''.join(random.choices(string.ascii_letters + string.digits, k=5)) + ".png"
        print(f"Banacche {filename} - {prompt} - 1024x512 te")
        # FIX 2: steps + guidance_scale add korlam - Nahole LoRA effect kom asbe
        image = pipe(
            prompt,
            width=1024,
            height=512,
            num_inference_steps=30,
            guidance_scale=7.5
        ).images[0]
        image.save(filename)
        count += 1
        print("10 sec ghumacchi...")
        time.sleep(10)
        while True:
            cpu = psutil.cpu_percent(interval=1)
            if cpu < 60:
                break
            time.sleep(5)
except KeyboardInterrupt:
    print(f"Total {count-1} ta banaise!")
