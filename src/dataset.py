import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 127.5 - 1.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)


class Youtube8MSequenceDataset(Dataset):
    """
    Expected structure:
      root/
        video_001/
          000001.jpg
          000002.jpg
        video_002/
          ...
    """

    def __init__(self, root: str, crop_size_hr: int = 128, upscale: int = 2, seq_len: int = 5, max_frames: int = 0):
        self.root = Path(root)
        self.crop_size_hr = crop_size_hr
        self.upscale = upscale
        self.crop_size_lr = crop_size_hr // upscale
        self.seq_len = seq_len
        if self.seq_len < 3 or self.seq_len % 2 == 0:
            raise ValueError("seq_len must be odd and >= 3")
        self.items = self._collect_sequences(max_frames=max_frames)
        if not self.items:
            raise ValueError(f"No valid frame sequences found in: {self.root}")

    def _collect_sequences(self, max_frames: int) -> List[List[Path]]:
        exts = {".jpg", ".jpeg", ".png"}
        seqs: List[List[Path]] = []
        collected = 0
        for video_dir in sorted([p for p in self.root.iterdir() if p.is_dir()]):
            frames = [p for p in sorted(video_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]
            if len(frames) < self.seq_len:
                continue
            for i in range(0, len(frames) - self.seq_len + 1):
                seqs.append(frames[i : i + self.seq_len])
                collected += self.seq_len
                if max_frames > 0 and collected >= max_frames:
                    return seqs
        return seqs

    def _random_crop(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if h < self.crop_size_hr or w < self.crop_size_hr:
            new_h = max(h, self.crop_size_hr)
            new_w = max(w, self.crop_size_hr)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            h, w = img.shape[:2]

        y = random.randint(0, h - self.crop_size_hr)
        x = random.randint(0, w - self.crop_size_hr)
        return img[y : y + self.crop_size_hr, x : x + self.crop_size_hr]

    def _make_lr(self, hr: np.ndarray) -> np.ndarray:
        return cv2.resize(hr, (self.crop_size_lr, self.crop_size_lr), interpolation=cv2.INTER_AREA)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_paths = self.items[idx]
        imgs = []
        for p in seq_paths:
            img = cv2.imread(str(p))
            if img is None:
                raise ValueError(f"Failed to load frame: {p}")
            imgs.append(img)

        h, w = imgs[0].shape[:2]
        if h < self.crop_size_hr or w < self.crop_size_hr:
            new_h = max(h, self.crop_size_hr)
            new_w = max(w, self.crop_size_hr)
            imgs = [cv2.resize(im, (new_w, new_h), interpolation=cv2.INTER_CUBIC) for im in imgs]
            h, w = new_h, new_w

        y = random.randint(0, h - self.crop_size_hr)
        x = random.randint(0, w - self.crop_size_hr)
        hr_clip = [im[y : y + self.crop_size_hr, x : x + self.crop_size_hr] for im in imgs]
        lr_clip = [self._make_lr(hr) for hr in hr_clip]

        hr_tensors = torch.stack([_to_tensor(fr) for fr in hr_clip], dim=0)
        lr_tensors = torch.stack([_to_tensor(fr) for fr in lr_clip], dim=0)
        hr_center = hr_tensors[self.seq_len // 2]
        return lr_tensors, hr_tensors, hr_center
