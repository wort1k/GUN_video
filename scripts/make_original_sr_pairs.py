from pathlib import Path
import argparse

import cv2
import numpy as np


def make_pair(hr: np.ndarray, sr: np.ndarray) -> np.ndarray:
    left = hr.copy()
    right = sr.copy()
    cv2.putText(left, "Original (HR reference)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(right, "ESRGAN-3D SR", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    return np.concatenate([left, right], axis=1)


def read_all_frames(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def main():
    parser = argparse.ArgumentParser(description="Create frame comparisons: Original | SR")
    parser.add_argument(
        "--eval-root",
        type=str,
        default="outputs/aggressive_multi_video_eval_epoch41",
        help="Directory with *_hr.mp4 and *_sr.mp4 files",
    )
    parser.add_argument(
        "--frame-ids",
        type=str,
        default="5,20,40",
        help="Comma-separated frame indices to export",
    )
    parser.add_argument(
        "--out-dir-name",
        type=str,
        default="sample_frames_original_sr",
        help="Name of output folder inside eval-root",
    )
    args = parser.parse_args()

    eval_root = Path(args.eval_root)
    out_dir = eval_root / args.out_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_ids = [int(x.strip()) for x in args.frame_ids.split(",") if x.strip()]

    hr_videos = sorted(eval_root.glob("*_hr.mp4"))
    if not hr_videos:
        raise RuntimeError(f"No *_hr.mp4 videos found in: {eval_root}")

    total_saved = 0
    for hr_path in hr_videos:
        base = hr_path.name.replace("_hr.mp4", "")
        sr_path = eval_root / f"{base}_sr.mp4"
        if not sr_path.exists():
            print(f"Skip {base}: missing {sr_path.name}")
            continue

        hr_frames = read_all_frames(hr_path)
        sr_frames = read_all_frames(sr_path)
        n = min(len(hr_frames), len(sr_frames))
        if n == 0:
            print(f"Skip {base}: empty video")
            continue

        for fid in frame_ids:
            idx = min(max(fid, 0), n - 1)
            pair = make_pair(hr_frames[idx], sr_frames[idx])
            out_path = out_dir / f"{base}_orig_sr_frame_{idx:03d}.jpg"
            cv2.imwrite(str(out_path), pair)
            total_saved += 1

    print(f"Saved {total_saved} frame pairs to: {out_dir}")


if __name__ == "__main__":
    main()
