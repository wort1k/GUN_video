from pathlib import Path
import argparse

import cv2
import numpy as np
import torch

from model import GeneratorVideoESRGAN


def frame_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    chw = np.transpose(rgb, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def tensor_to_frame(t: torch.Tensor) -> np.ndarray:
    t = t.squeeze(0).detach().cpu().numpy()
    hwc = np.transpose(t, (1, 2, 0))
    hwc = np.clip((hwc + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hwc, cv2.COLOR_RGB2BGR)


def build_clip(frames, center_idx: int, radius: int):
    clip = []
    for t in range(center_idx - radius, center_idx + radius + 1):
        tt = min(max(t, 0), len(frames) - 1)
        clip.append(frame_to_tensor(frames[tt]).squeeze(0))
    return torch.stack(clip, dim=0).unsqueeze(0)


def run(
    input_video: str,
    output_video: str,
    weights: str,
    upscale: int = 2,
    num_res_blocks: int = 12,
    seq_len: int = 5,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GeneratorVideoESRGAN(upscale=upscale, num_blocks=num_res_blocks).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open input: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_w, out_h = w * upscale, h * upscale
    Path(output_video).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 24,
        (out_w, out_h),
    )

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    radius = seq_len // 2
    with torch.no_grad():
        for i in range(len(frames)):
            clip = build_clip(frames, i, radius).to(device)
            sr = model(clip)
            out = tensor_to_frame(sr)
            writer.write(out)

    writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video SR inference with ESRGAN-3D generator")
    parser.add_argument("--input-video", required=True, type=str)
    parser.add_argument("--output-video", required=True, type=str)
    parser.add_argument("--weights", required=True, type=str)
    parser.add_argument("--upscale", type=int, default=2)
    parser.add_argument("--num-res-blocks", type=int, default=12)
    parser.add_argument("--seq-len", type=int, default=5)
    args = parser.parse_args()

    run(
        input_video=args.input_video,
        output_video=args.output_video,
        weights=args.weights,
        upscale=args.upscale,
        num_res_blocks=args.num_res_blocks,
        seq_len=args.seq_len,
    )
