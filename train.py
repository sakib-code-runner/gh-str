# train.py - FINAL - r=32
import os, glob, torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from diffusers import StableDiffusionPipeline, DDPMScheduler
from transformers import CLIPTokenizer
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW

MODEL = "stablediffusionapi/anything-v5"
DATA_DIR = "data"
OUTPUT = "anime-core"
WIDTH, HEIGHT = 1024, 512
EPOCHS = 50  # 100 ta chobi hole 10, 20 ta chobi hole 50
LR = 1e-4

print(f"Training Suru - {WIDTH}x{HEIGHT} - r=32")

class MyData(Dataset):
    def __init__(self):
        self.files = sorted(glob.glob(f"{DATA_DIR}/*.jpg") + glob.glob(f"{DATA_DIR}/*.png") + glob.glob(f"{DATA_DIR}/*.jpeg"))
        self.tokenizer = CLIPTokenizer.from_pretrained(MODEL, subfolder="tokenizer")
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        path = self.files[i]
        img = Image.open(path).convert("RGB").resize((WIDTH, HEIGHT), Image.LANCZOS)
        img = np.array(img).astype(np.float32) / 127.5 - 1.0
        img = torch.tensor(img).permute(2,0,1).float()
        txt_path = path.rsplit(".",1)[0] + ".txt"
        with open(txt_path, "r") as f:
            txt = f.read().strip()
        tokens = self.tokenizer(txt, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        return {"image": img, "input_ids": tokens.input_ids[0]}

pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16)
pipe.to("cuda")
pipe.vae.requires_grad_(False)
pipe.text_encoder.requires_grad_(False)
pipe.unet.requires_grad_(False)

# EKHANE BODLANO - r=32
lora_config = LoraConfig(r=32, lora_alpha=64, target_modules=["to_q","to_k","to_v","to_out.0"])
pipe.unet = get_peft_model(pipe.unet, lora_config)
pipe.unet.print_trainable_parameters()

opt = AdamW(pipe.unet.parameters(), lr=LR)
data = MyData()
loader = torch.utils.data.DataLoader(data, batch_size=1, shuffle=True)
scheduler = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler")

print(f"Total chobi: {len(data)}, Total Steps: {len(data)*EPOCHS}")

pipe.unet.train()
step = 0
for epoch in range(EPOCHS):
    for batch in loader:
        img = batch["image"].to("cuda", dtype=torch.float16)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16):
                latents = pipe.vae.encode(img).latent_dist.sample() * 0.18215
            text_emb = pipe.text_encoder(batch["input_ids"].to("cuda"))[0]
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, 1000, (1,), device="cuda").long()
        noisy = scheduler.add_noise(latents, noise, timesteps)
        pred = pipe.unet(noisy, timesteps, text_emb).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise.float())
        loss.backward()
        opt.step()
        opt.zero_grad()
        step += 1
        if step % 50 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Step {step} | Loss {loss.item():.4f}")

os.makedirs(OUTPUT, exist_ok=True)
pipe.unet.save_pretrained(OUTPUT)
print(f"HOYE GESE! {OUTPUT} e save hoise! r=32 te shikha sesh!")
