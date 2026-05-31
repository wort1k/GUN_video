from pathlib import Path
import math
import csv
import sys
import argparse

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from model import GeneratorVideoESRGAN  # noqa: E402


def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def ssim_gray(img1: np.ndarray, img2: np.ndarray) -> float:
    x = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    num = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(num / (den + 1e-12)))


def bgr_to_tensor(frame: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    chw = np.transpose(rgb, (2, 0, 1))
    return torch.from_numpy(chw)


def tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    hwc = np.transpose(arr, (1, 2, 0))
    hwc = np.clip((hwc + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hwc, cv2.COLOR_RGB2BGR)


def write_video(path: Path, frames, fps: int = 10):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        wr.write(fr)
    wr.release()


def make_triptych(hr: np.ndarray, bic: np.ndarray, sr: np.ndarray) -> np.ndarray:
    labels = [("HR reference", hr), ("Bicubic x2", bic), ("ESRGAN-3D", sr)]
    panes = []
    for label, img in labels:
        pane = img.copy()
        cv2.putText(pane, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        panes.append(pane)
    return np.concatenate(panes, axis=1)


def main():
    parser = argparse.ArgumentParser(description="Multi-video evaluation for ESRGAN-3D checkpoints")
    parser.add_argument("--weights", type=str, default=str(ROOT / "checkpoints" / "generator_epoch_50.pt"))
    parser.add_argument("--frames-root", type=str, default=str(ROOT / "data" / "youtube8m_frames"))
    parser.add_argument("--out-root", type=str, default=str(ROOT / "outputs" / "multi_video_eval_epoch50"))
    parser.add_argument("--num-videos", type=int, default=5)
    parser.add_argument("--num-frames", type=int, default=60)
    parser.add_argument("--seq-len", type=int, default=3)
    parser.add_argument("--num-res-blocks", type=int, default=12)
    parser.add_argument("--upscale", type=int, default=2)
    args = parser.parse_args()

    weights = Path(args.weights)
    frames_root = Path(args.frames_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    frames_out = out_root / "sample_frames"
    frames_out.mkdir(parents=True, exist_ok=True)

    if not weights.exists():
        raise FileNotFoundError(f"Missing checkpoint: {weights}")

    candidates = sorted([p for p in frames_root.iterdir() if p.is_dir()])
    selected = []
    for d in candidates:
        imgs = sorted(d.glob("*.jpg"))
        if len(imgs) >= 60:
            selected.append(d)
        if len(selected) >= args.num_videos:
            break
    if not selected:
        raise RuntimeError("No suitable video folders (>=60 frames) found.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GeneratorVideoESRGAN(num_blocks=args.num_res_blocks, upscale=args.upscale).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()

    rows = []
    all_psnr_b, all_psnr_sr, all_ssim_b, all_ssim_sr = [], [], [], []

    for vid_idx, folder in enumerate(selected, start=1):
        img_paths = sorted(folder.glob("*.jpg"))[: args.num_frames]
        hr = [cv2.imread(str(p)) for p in img_paths]
        hr = [f for f in hr if f is not None]
        if len(hr) < 30:
            continue

        h, w = hr[0].shape[:2]
        h2, w2 = (h // 2) * 2, (w // 2) * 2
        hr = [fr[:h2, :w2] for fr in hr]
        lr = [cv2.resize(fr, (w2 // 2, h2 // 2), interpolation=cv2.INTER_AREA) for fr in hr]
        bic = [cv2.resize(fr, (w2, h2), interpolation=cv2.INTER_CUBIC) for fr in lr]

        # SR inference clip-by-clip
        lr_t = [bgr_to_tensor(fr) for fr in lr]
        sr = []
        radius = args.seq_len // 2
        with torch.no_grad():
            for i in range(len(lr_t)):
                ids = [min(max(i + k, 0), len(lr_t) - 1) for k in range(-radius, radius + 1)]
                clip = torch.stack([lr_t[j] for j in ids], dim=0).unsqueeze(0).to(device)
                out = model(clip)[0]
                sr.append(tensor_to_bgr(out))

        n = min(len(hr), len(bic), len(sr))
        hr, bic, sr = hr[:n], bic[:n], sr[:n]

        psnr_b = float(np.mean([psnr(hr[i], bic[i]) for i in range(n)]))
        psnr_sr = float(np.mean([psnr(hr[i], sr[i]) for i in range(n)]))
        ssim_b = float(np.mean([ssim_gray(hr[i], bic[i]) for i in range(n)]))
        ssim_sr = float(np.mean([ssim_gray(hr[i], sr[i]) for i in range(n)]))

        all_psnr_b.append(psnr_b)
        all_psnr_sr.append(psnr_sr)
        all_ssim_b.append(ssim_b)
        all_ssim_sr.append(ssim_sr)

        # Save videos for visual comparison
        write_video(out_root / f"{folder.name}_hr.mp4", hr, fps=10)
        write_video(out_root / f"{folder.name}_lr.mp4", lr, fps=10)
        write_video(out_root / f"{folder.name}_bicubic.mp4", bic, fps=10)
        write_video(out_root / f"{folder.name}_sr.mp4", sr, fps=10)

        # Save several triptych frames
        sample_ids = [5, 20, 40]
        for sid in sample_ids:
            sid = min(max(sid, 0), n - 1)
            trip = make_triptych(hr[sid], bic[sid], sr[sid])
            cv2.imwrite(str(frames_out / f"{folder.name}_frame_{sid:03d}.jpg"), trip)

        rows.append(
            {
                "video": folder.name,
                "frames": n,
                "psnr_bicubic": psnr_b,
                "psnr_sr": psnr_sr,
                "ssim_bicubic": ssim_b,
                "ssim_sr": ssim_sr,
                "psnr_gain": psnr_sr - psnr_b,
                "ssim_gain": ssim_sr - ssim_b,
            }
        )

    # Save CSV
    csv_path = out_root / "metrics_per_video.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video",
                "frames",
                "psnr_bicubic",
                "psnr_sr",
                "ssim_bicubic",
                "ssim_sr",
                "psnr_gain",
                "ssim_gain",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_path = out_root / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"videos={len(rows)}\n")
        f.write(f"mean_psnr_bicubic={np.mean(all_psnr_b):.4f}\n")
        f.write(f"mean_psnr_sr={np.mean(all_psnr_sr):.4f}\n")
        f.write(f"mean_ssim_bicubic={np.mean(all_ssim_b):.4f}\n")
        f.write(f"mean_ssim_sr={np.mean(all_ssim_sr):.4f}\n")
        f.write(f"mean_psnr_gain={np.mean(np.array(all_psnr_sr) - np.array(all_psnr_b)):.4f}\n")
        f.write(f"mean_ssim_gain={np.mean(np.array(all_ssim_sr) - np.array(all_ssim_b)):.4f}\n")

    print(f"Saved: {csv_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved frame previews to: {frames_out}")


if __name__ == "__main__":
    main()
