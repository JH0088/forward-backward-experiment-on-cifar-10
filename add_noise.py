import torch
import torchvision.transforms as T
import matplotlib.pyplot as plt
from torchvision.datasets import CIFAR10
from diffusers import UNet2DModel, DDPMScheduler
import os
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "./model_epoch_250.pt"
SAVE_DIR = "./generated_images"

os.makedirs(SAVE_DIR, exist_ok=True)

# Define model
model = UNet2DModel(
    sample_size=32,
    in_channels=3,
    out_channels=3,
    layers_per_block=2,
    block_out_channels=(128, 128, 256, 256),
    down_block_types=("DownBlock2D",) * 4,
    up_block_types=("UpBlock2D",) * 4
).to(DEVICE)

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.eval()

# Dataset
transform = T.Compose([
    T.ToTensor(),
    T.Normalize([0.5], [0.5])
])
#dataset = CIFAR10(root="./data", train=False, download=True, transform=transform)
from torch.utils.data import Subset

dataset = CIFAR10(root="./data", train=False, download=False, transform=transform)

# Reverse normalization for saving images
to_pil = T.Compose([
    T.Normalize(mean=[0], std=[1/0.5]),
    T.Normalize(mean=[-0.5], std=[1]),
    T.ToPILImage()
])

for STEPS in [100, 200, 300, 400, 500, 600, 700, 800, 900]:
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
    output_dir = os.path.join(SAVE_DIR, f"steps_{STEPS}")
    os.makedirs(output_dir, exist_ok=True)

    for idx, (image, _) in tqdm(enumerate(dataset), total=len(dataset), desc=f"DDPM-{STEPS} steps"):

        image = image.unsqueeze(0).to(DEVICE)
        noise = torch.randn_like(image)
        t_start = torch.tensor([STEPS], device=DEVICE)
        x_t = noise_scheduler.add_noise(image, noise, t_start)

        with torch.no_grad():
            x = x_t
            for t in reversed(range(STEPS + 1)):
                t_tensor = torch.tensor([t], device=DEVICE)
                noise_pred = model(x, t_tensor).sample
                x = noise_scheduler.step(noise_pred, t, x).prev_sample

        reconstructed_img = to_pil(x.squeeze(0).cpu())
        reconstructed_img.save(os.path.join(output_dir, f"img_{idx:05d}.png"))
