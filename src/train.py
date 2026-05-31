from pathlib import Path
import argparse
import re
from datetime import datetime

import torch
import torch.nn as nn
import yaml
from torchvision import models
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import Youtube8MSequenceDataset
from model import Discriminator3D, GeneratorVideoESRGAN


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_epoch_from_ckpt(path: str) -> int:
    m = re.search(r"epoch_(\d+)\.pt$", path)
    return int(m.group(1)) if m else 0


def append_log(log_path: Path, message: str):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def train(cfg_path: str = "config.yaml", resume_g: str = "", resume_d: str = "", start_epoch: int = 1):
    cfg = load_config(cfg_path)
    d_update_every = cfg["train"].get("d_update_every", 2)
    real_label = float(cfg["train"].get("label_smooth_real", 0.9))
    fake_label = float(cfg["train"].get("label_fake", 0.0))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found. Training is configured to run on video card only.")
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    print("Using device: cuda")

    ds = Youtube8MSequenceDataset(
        root=cfg["data"]["root"],
        crop_size_hr=cfg["data"]["crop_size_hr"],
        upscale=cfg["model"]["upscale"],
        seq_len=cfg["data"]["seq_len"],
        max_frames=cfg["data"]["max_frames"],
    )
    dl = DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
    )

    G = GeneratorVideoESRGAN(
        num_blocks=cfg["model"]["num_res_blocks"],
        upscale=cfg["model"]["upscale"],
    ).to(device)
    D = Discriminator3D().to(device)

    inferred_start = start_epoch
    if resume_g:
        G.load_state_dict(torch.load(resume_g, map_location=device))
        inferred_start = max(inferred_start, parse_epoch_from_ckpt(resume_g) + 1)
        print(f"Loaded generator checkpoint: {resume_g}")
    if resume_d:
        D.load_state_dict(torch.load(resume_d, map_location=device))
        inferred_start = max(inferred_start, parse_epoch_from_ckpt(resume_d) + 1)
        print(f"Loaded discriminator checkpoint: {resume_d}")

    l1 = nn.L1Loss()
    bce = nn.BCEWithLogitsLoss()
    vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features[:35].to(device).eval()
    for p in vgg.parameters():
        p.requires_grad = False

    opt_g = torch.optim.Adam(G.parameters(), lr=cfg["train"]["lr_g"], betas=(0.9, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg["train"]["lr_d"], betas=(0.9, 0.999))
    scaler_g = torch.cuda.amp.GradScaler()
    scaler_d = torch.cuda.amp.GradScaler()

    out_dir = Path(cfg["train"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    append_log(log_path, f"[{datetime.now().isoformat(timespec='seconds')}] training started")

    for epoch in range(inferred_start, cfg["train"]["epochs"] + 1):
        pbar = tqdm(dl, desc=f"Epoch {epoch}/{cfg['train']['epochs']}")
        for step, (lr_clip, hr_clip, hr_center) in enumerate(pbar, start=1):
            lr_clip = lr_clip.to(device)
            hr_clip = hr_clip.to(device)
            hr_center = hr_center.to(device)

            valid = torch.full((lr_clip.size(0), 1), real_label, device=device)
            fake = torch.full((lr_clip.size(0), 1), fake_label, device=device)
            center_idx = hr_clip.size(1) // 2

            # --- Train Discriminator ---
            if step % d_update_every == 0:
                with torch.no_grad():
                    with torch.cuda.amp.autocast():
                        sr_detached = G(lr_clip)
                    fake_clip = hr_clip.clone()
                    fake_clip[:, center_idx] = sr_detached
                with torch.cuda.amp.autocast():
                    pred_real = D(hr_clip)
                    pred_fake = D(fake_clip)
                    d_loss = 0.5 * (bce(pred_real, valid) + bce(pred_fake, fake))

                opt_d.zero_grad(set_to_none=True)
                scaler_d.scale(d_loss).backward()
                scaler_d.step(opt_d)
                scaler_d.update()
            else:
                d_loss = torch.zeros((), device=device)

            # --- Train Generator ---
            with torch.cuda.amp.autocast():
                sr = G(lr_clip)
                fake_clip_g = hr_clip.clone()
                fake_clip_g[:, center_idx] = sr
                pred_sr = D(fake_clip_g)

                pixel_loss = l1(sr, hr_center)
                perceptual_loss = l1(vgg((sr + 1) / 2), vgg((hr_center + 1) / 2))
                temporal_target = 0.5 * (hr_clip[:, center_idx - 1] + hr_clip[:, center_idx + 1])
                temporal_loss = l1(sr, temporal_target)
                adv_loss = bce(pred_sr, valid)
                g_loss = (
                    cfg["train"]["lambda_pixel"] * pixel_loss
                    + cfg["train"]["lambda_perceptual"] * perceptual_loss
                    + cfg["train"]["lambda_temporal"] * temporal_loss
                    + cfg["train"]["lambda_adv"] * adv_loss
                )

            opt_g.zero_grad(set_to_none=True)
            scaler_g.scale(g_loss).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            pbar.set_postfix(
                d_loss=f"{d_loss.item():.4f}",
                g_loss=f"{g_loss.item():.4f}",
                pixel=f"{pixel_loss.item():.4f}",
                perc=f"{perceptual_loss.item():.4f}",
                temp=f"{temporal_loss.item():.4f}",
                adv=f"{adv_loss.item():.4f}",
            )

            if step % cfg["train"]["log_every"] == 0:
                append_log(
                    log_path,
                    (
                        f"[{datetime.now().isoformat(timespec='seconds')}] "
                        f"epoch={epoch}/{cfg['train']['epochs']} step={step}/{len(dl)} "
                        f"d_loss={d_loss.item():.4f} g_loss={g_loss.item():.4f} "
                        f"pixel={pixel_loss.item():.4f} perc={perceptual_loss.item():.4f} "
                        f"temp={temporal_loss.item():.4f} adv={adv_loss.item():.4f}"
                    ),
                )

        if epoch % cfg["train"]["save_every"] == 0 or epoch == cfg["train"]["epochs"]:
            torch.save(G.state_dict(), out_dir / f"generator_epoch_{epoch}.pt")
            torch.save(D.state_dict(), out_dir / f"discriminator_epoch_{epoch}.pt")
            append_log(log_path, f"[{datetime.now().isoformat(timespec='seconds')}] saved checkpoints for epoch {epoch}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ESRGAN-3D video SR model")
    parser.add_argument("--config", type=str, default="config_aggressive_x2.yaml")
    parser.add_argument("--resume-g", type=str, default="")
    parser.add_argument("--resume-d", type=str, default="")
    parser.add_argument("--start-epoch", type=int, default=1)
    args = parser.parse_args()
    train(cfg_path=args.config, resume_g=args.resume_g, resume_d=args.resume_d, start_epoch=args.start_epoch)
