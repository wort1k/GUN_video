import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from typing import List

import requests
import imageio_ffmpeg


TRAIN_JSON_URL = "https://drive.google.com/uc?id=1V0bBAIY5HHNHFy-LQof4E2o58fpbF7z0"
VAL_JSON_URL = "https://drive.google.com/uc?id=1B7Hik4rO_h-a9bXLu7cfbGecTufUbghz"
TRAIN_IDS_ZIP_URL = "https://raw.githubusercontent.com/jmhessel/YT8M-ids/master/training_ids.zip"


def download_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def read_urls_from_json(path: Path, limit: int) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # This dataset has different possible key names in forks.
    urls = []
    for row in data:
        if isinstance(row, dict):
            url = row.get("url") or row.get("youtube_url") or row.get("video_url")
            if url:
                urls.append(url)
        elif isinstance(row, list) and row:
            # fallback: first item may be URL
            if isinstance(row[0], str) and row[0].startswith("http"):
                urls.append(row[0])
        if limit > 0 and len(urls) >= limit:
            break
    return urls


def read_urls_from_ids_zip(path: Path, limit: int) -> List[str]:
    urls = []
    with zipfile.ZipFile(path, "r") as zf:
        members = zf.namelist()
        if not members:
            return urls
        with zf.open(members[0], "r") as f:
            for raw in f:
                vid = raw.decode("utf-8", errors="ignore").strip()
                if vid:
                    urls.append(f"https://www.youtube.com/watch?v={vid}")
                if limit > 0 and len(urls) >= limit:
                    break
    return urls


def run_command(cmd: List[str]):
    print("RUN:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def resolve_ffmpeg() -> str:
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "ffmpeg"
    except Exception:
        return imageio_ffmpeg.get_ffmpeg_exe()


def main():
    parser = argparse.ArgumentParser(description="Quick YouTube-8M preparation for GAN video SR")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--limit", type=int, default=20, help="How many videos to download")
    parser.add_argument("--fps", type=int, default=5, help="Frame extraction FPS")
    parser.add_argument("--max-seconds", type=int, default=20, help="Keep only first N seconds")
    parser.add_argument("--workspace", type=str, default="data/youtube8m_raw")
    parser.add_argument("--frames-out", type=str, default="data/youtube8m_frames")
    args = parser.parse_args()

    ffmpeg_bin = resolve_ffmpeg()

    ws = Path(args.workspace)
    videos_dir = ws / "videos"
    meta_dir = ws / "meta"
    videos_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    frames_root = Path(args.frames_out)
    frames_root.mkdir(parents=True, exist_ok=True)

    urls: List[str] = []
    url = TRAIN_JSON_URL if args.split == "train" else VAL_JSON_URL
    meta_json = meta_dir / f"{args.split}.json"
    if not meta_json.exists():
        print(f"Downloading metadata: {url}")
        try:
            download_file(url, meta_json)
        except Exception:
            pass
    if meta_json.exists():
        try:
            urls = read_urls_from_json(meta_json, args.limit)
        except Exception:
            urls = []

    if not urls and args.split == "train":
        ids_zip = meta_dir / "training_ids.zip"
        if not ids_zip.exists():
            print(f"Fallback metadata download: {TRAIN_IDS_ZIP_URL}")
            download_file(TRAIN_IDS_ZIP_URL, ids_zip)
        urls = read_urls_from_ids_zip(ids_zip, max(args.limit * 6, args.limit))

    if not urls:
        raise RuntimeError("No video URLs were found in downloaded metadata.")

    print(f"Found {len(urls)} candidate urls")
    success_count = 0
    for i, video_url in enumerate(urls):
        if success_count >= args.limit:
            break
        video_id = f"video_{i:06d}"
        video_path = videos_dir / f"{video_id}.mp4"
        frame_dir = frames_root / video_id
        frame_dir.mkdir(parents=True, exist_ok=True)
        try:
            if not video_path.exists():
                run_command(
                    [
                        "yt-dlp",
                        "-f",
                        "mp4/best",
                        "--merge-output-format",
                        "mp4",
                        "-o",
                        str(video_path),
                        video_url,
                    ]
                )

            run_command(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(video_path),
                    "-t",
                    str(args.max_seconds),
                    "-vf",
                    f"fps={args.fps}",
                    "-q:v",
                    "2",
                    str(frame_dir / "%06d.jpg"),
                ]
            )
            success_count += 1
            print(f"OK: {success_count}/{args.limit} -> {video_id}")
        except Exception as exc:
            print(f"SKIP: {video_id} ({video_url}) due to: {exc}")
            continue

    print("Done.")
    print(f"Successful videos: {success_count}/{args.limit}")
    print(f"Raw videos: {videos_dir}")
    print(f"Frames: {frames_root}")


if __name__ == "__main__":
    main()
