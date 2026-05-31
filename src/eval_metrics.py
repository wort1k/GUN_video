import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

from model import GeneratorVideoESRGAN


def to_model_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    chw = np.transpose(rgb, (2, 0, 1))
    return torch.from_numpy(chw)


def from_model_tensor(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    hwc = np.transpose(arr, (1, 2, 0))
    rgb = np.clip((hwc + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def collect_frames(video_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    return [p for p in sorted(video_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    if mse == 0:
        return 99.0
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def calc_ssim(a: np.ndarray, b: np.ndarray) -> float:
    a_rgb = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    b_rgb = cv2.cvtColor(b, cv2.COLOR_BGR2RGB)
    return float(ssim(a_rgb, b_rgb, data_range=255, channel_axis=2))


def main():
    parser = argparse.ArgumentParser(description="Evaluate PSNR/SSIM on synthetic LR->SR restoration.")
    parser.add_argument("--frames-root", type=str, required=True, help="Path to youtube8m_frames root")
    parser.add_argument("--video-id", type=str, required=True, help="Video folder name, e.g. video_000000")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--seq-len", type=int, default=5)
    parser.add_argument("--upscale", type=int, default=2)
    parser.add_argument("--num-res-blocks", type=int, default=12)
    parser.add_argument("--max-samples", type=int, default=30)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GeneratorVideoESRGAN(upscale=args.upscale, num_blocks=args.num_res_blocks).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    video_dir = Path(args.frames_root) / args.video_id
    frames = collect_frames(video_dir)
    if len(frames) < args.seq_len:
        raise ValueError(f"Not enough frames in {video_dir}. Need at least {args.seq_len}.")

    radius = args.seq_len // 2
    idxs = list(range(radius, len(frames) - radius))
    if args.max_samples > 0:
        idxs = idxs[: args.max_samples]

    psnr_sr_vals = []
    ssim_sr_vals = []
    psnr_bic_vals = []
    ssim_bic_vals = []

    with torch.no_grad():
        for i in idxs:
            hr_clip = []
            lr_clip = []
            for t in range(i - radius, i + radius + 1):
                hr = cv2.imread(str(frames[t]))
                if hr is None:
                    continue
                h, w = hr.shape[:2]
                h2, w2 = (h // args.upscale) * args.upscale, (w // args.upscale) * args.upscale
                hr = hr[:h2, :w2]
                lr = cv2.resize(hr, (w2 // args.upscale, h2 // args.upscale), interpolation=cv2.INTER_AREA)
                hr_clip.append(hr)
                lr_clip.append(lr)

            if len(hr_clip) != args.seq_len:
                continue

            lr_t = torch.stack([to_model_tensor(fr) for fr in lr_clip], dim=0).unsqueeze(0).to(device)
            sr_t = model(lr_t).squeeze(0)
            sr = from_model_tensor(sr_t)

            hr_center = hr_clip[radius]
            bic = cv2.resize(lr_clip[radius], (hr_center.shape[1], hr_center.shape[0]), interpolation=cv2.INTER_CUBIC)

            psnr_sr_vals.append(psnr(sr, hr_center))
            ssim_sr_vals.append(calc_ssim(sr, hr_center))
            psnr_bic_vals.append(psnr(bic, hr_center))
            ssim_bic_vals.append(calc_ssim(bic, hr_center))

    if not psnr_sr_vals:
        raise RuntimeError("No valid samples were evaluated.")

    print(f"Samples: {len(psnr_sr_vals)}")
    print(f"SR    PSNR: {np.mean(psnr_sr_vals):.4f} dB")
    print(f"SR    SSIM: {np.mean(ssim_sr_vals):.4f}")
    print(f"Bicubic PSNR: {np.mean(psnr_bic_vals):.4f} dB")
    print(f"Bicubic SSIM: {np.mean(ssim_bic_vals):.4f}")


if __name__ == "__main__":
    main()
