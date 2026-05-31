"""
Download YouTube-8M videos by index slice inside training_ids.zip (same pipeline as prepare_youtube8m.py).
Use --offset to start from the middle or near the end of the ID list.
"""
import argparse
import subprocess
import zipfile
from pathlib import Path
from typing import List

import imageio_ffmpeg
import requests

TRAIN_IDS_ZIP_URL = "https://raw.githubusercontent.com/jmhessel/YT8M-ids/master/training_ids.zip"


def download_file(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def read_urls_from_ids_zip_slice(zip_path: Path, offset: int, max_urls: int) -> List[str]:
    urls: List[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        if not members:
            return urls
        skipped = 0
        with zf.open(members[0], "r") as f:
            for raw in f:
                if skipped < offset:
                    skipped += 1
                    continue
                vid = raw.decode("utf-8", errors="ignore").strip()
                if vid:
                    urls.append(f"https://www.youtube.com/watch?v={vid}")
                if len(urls) >= max_urls:
                    break
    return urls


def resolve_ffmpeg() -> str:
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "ffmpeg"
    except Exception:
        return imageio_ffmpeg.get_ffmpeg_exe()


def run_command(cmd: List[str]):
    print("RUN:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Download YT8M slice by line offset in training_ids.zip")
    parser.add_argument("--offset", type=int, required=True, help="Number of ID lines to skip from start of list")
    parser.add_argument("--pool", type=int, default=400, help="How many candidate URLs to read after offset")
    parser.add_argument("--limit", type=int, default=50, help="Target successful downloads")
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--max-seconds", type=int, default=20)
    parser.add_argument("--workspace", type=str, default="data/disc_eval_slice_raw")
    parser.add_argument("--frames-out", type=str, required=True, help="Root for frame folders")
    parser.add_argument("--name-prefix", type=str, default="holdout", help="Folder name prefix, e.g. mid or end")
    args = parser.parse_args()

    ffmpeg_bin = resolve_ffmpeg()
    ws = Path(args.workspace)
    videos_dir = ws / "videos"
    meta_dir = ws / "meta"
    videos_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    frames_root = Path(args.frames_out)
    frames_root.mkdir(parents=True, exist_ok=True)

    ids_zip = meta_dir / "training_ids.zip"
    if not ids_zip.exists():
        print(f"Downloading ID list: {TRAIN_IDS_ZIP_URL}")
        download_file(TRAIN_IDS_ZIP_URL, ids_zip)

    urls = read_urls_from_ids_zip_slice(ids_zip, args.offset, args.pool)
    if not urls:
        raise RuntimeError(f"No URLs read at offset={args.offset} pool={args.pool}")

    print(f"Candidates after offset: {len(urls)}")
    success_count = 0
    for i, video_url in enumerate(urls):
        if success_count >= args.limit:
            break
        video_id = f"{args.name_prefix}_{success_count:06d}"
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
            print(f"SKIP: {video_url} due to: {exc}")
            continue

    print("Done.")
    print(f"Successful videos: {success_count}/{args.limit}")
    print(f"Frames: {frames_root}")


if __name__ == "__main__":
    main()
