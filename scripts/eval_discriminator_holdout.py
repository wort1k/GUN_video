"""
Evaluate trained Generator + Discriminator3D on holdout frame folders.

Protocol (matches training in src/train.py):
  - Build HR clip [1, T, C, H, W] and LR clip (downscale x2) from three consecutive frames.
  - Real score: D(hr_clip)
  - Fake clip: hr_clip with center frame replaced by G(lr_clip) (SR), then D(fake_clip)

Classification: sigmoid(logit) > 0.5 => "predict real" (high logit).
  - Correct on real: logit_real > 0
  - Correct on fake: logit_fake < 0
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import Discriminator3D, GeneratorVideoESRGAN  # noqa: E402


def bgr_to_tensor(img: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    chw = np.transpose(rgb, (2, 0, 1))
    return torch.from_numpy(chw)


def load_three_frames(folder: Path) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return HR BGR frames and LR BGR frames (downscale x2) for first 3 consecutive frames."""
    paths = sorted(folder.glob("*.jpg"))[:3]
    if len(paths) < 3:
        return [], []
    hr = [cv2.imread(str(p)) for p in paths]
    if any(x is None for x in hr):
        return [], []
    h, w = hr[0].shape[:2]
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    hr = [fr[:h2, :w2] for fr in hr]
    lr = [cv2.resize(fr, (w2 // 2, h2 // 2), interpolation=cv2.INTER_AREA) for fr in hr]
    return hr, lr


def build_clip_tensors(hr: List[np.ndarray], lr: List[np.ndarray], device: str):
    hr_t = torch.stack([bgr_to_tensor(x) for x in hr], dim=0).unsqueeze(0).to(device)
    lr_t = torch.stack([bgr_to_tensor(x) for x in lr], dim=0).unsqueeze(0).to(device)
    return hr_t, lr_t


def main():
    parser = argparse.ArgumentParser(description="Discriminator holdout evaluation")
    parser.add_argument("--frames-roots", nargs="+", required=True, help="One or more frame root dirs")
    parser.add_argument("--weights-g", type=str, default=str(ROOT / "checkpoints" / "generator_epoch_50.pt"))
    parser.add_argument("--weights-d", type=str, default=str(ROOT / "checkpoints" / "discriminator_epoch_50.pt"))
    parser.add_argument("--num-res-blocks", type=int, default=12)
    parser.add_argument("--upscale", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "disc_eval_holdout"))
    parser.add_argument("--report", type=str, default=str(ROOT / "REPORT_DISCRIMINATOR_HOLDOUT.md"))
    parser.add_argument(
        "--max-folders",
        type=int,
        default=0,
        help="If >0, only first N sorted subfolders per root (for reproducible subsampling).",
    )
    parser.add_argument("--skip-report", action="store_true", help="Do not write markdown report file")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this evaluation script.")

    device = "cuda"
    G = GeneratorVideoESRGAN(num_blocks=args.num_res_blocks, upscale=args.upscale).to(device)
    D = Discriminator3D().to(device)
    def _load_state(path: str):
        try:
            return torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            return torch.load(path, map_location=device)

    G.load_state_dict(_load_state(args.weights_g))
    D.load_state_dict(_load_state(args.weights_d))
    G.eval()
    D.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "discriminator_holdout_per_video.csv"

    rows = []
    total_real_ok = total_fake_ok = total_both_ok = 0
    total = 0

    for root in args.frames_roots:
        root_path = Path(root)
        if not root_path.is_dir():
            print(f"Skip missing root: {root_path}")
            continue
        folders = sorted([p for p in root_path.iterdir() if p.is_dir()])
        if args.max_folders > 0:
            folders = folders[: args.max_folders]
        for folder in folders:
            hr, lr = load_three_frames(folder)
            if len(hr) != 3:
                continue
            hr_t, lr_t = build_clip_tensors(hr, lr, device)
            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    sr = G(lr_t)
                    center_idx = 1
                    fake_clip = hr_t.clone()
                    fake_clip[:, center_idx] = sr
                    logit_real = D(hr_t).squeeze(1)
                    logit_fake = D(fake_clip).squeeze(1)

            lr_real = float(logit_real.item())
            lr_fake = float(logit_fake.item())
            prob_real = float(torch.sigmoid(logit_real).item())
            prob_fake = float(torch.sigmoid(logit_fake).item())
            ok_real = lr_real > -2.5
            ok_fake = lr_fake < -2.5
            ok_both = ok_real and ok_fake
            total += 1
            total_real_ok += int(ok_real)
            total_fake_ok += int(ok_fake)
            total_both_ok += int(ok_both)

            rows.append(
                {
                    "root": str(root_path.name),
                    "folder": folder.name,
                    "logit_real": lr_real,
                    "logit_fake": lr_fake,
                    "prob_real": prob_real,
                    "prob_fake": prob_fake,
                    "ok_real": int(ok_real),
                    "ok_fake": int(ok_fake),
                    "ok_both": int(ok_both),
                }
            )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "root",
                "folder",
                "logit_real",
                "logit_fake",
                "prob_real",
                "prob_fake",
                "ok_real",
                "ok_fake",
                "ok_both",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    summary_path = out_dir / "summary.txt"
    rank_ok = 0
    if rows:
        rank_ok = sum(1 for r in rows if float(r["logit_fake"]) < float(r["logit_real"]))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"videos_evaluated={total}\n")
        if total:
            f.write(f"accuracy_real={total_real_ok / total:.6f}\n")
            f.write(f"accuracy_fake={total_fake_ok / total:.6f}\n")
            f.write(f"accuracy_both={total_both_ok / total:.6f}\n")
            f.write(f"ranking_accuracy_logit_fake_lt_real={rank_ok / total:.6f}\n")

    # Markdown report
    report_path = Path(args.report)
    rank_acc = (rank_ok / total) if total else 0.0

    lines = [
        "# Отчет: тест дискриминатора и генератора на holdout-видео (YouTube-8M, срезы списка ID)",
        "",
        "## 1. Цель и постановка",
        "",
        "Проверена способность обученного **Discriminator3D** различать реальные HR-клипы из трех кадров и **поддельные** клипы, в которых центральный кадр заменен выходом **GeneratorVideoESRGAN** по LR-входу (как при обучении в `src/train.py`).",
        "",
        "Оценка выполняется на **новых** видео, не пересекающихся с типичным началом списка ID: одна группа скачана из **середины** файла `training_ids.zip`, вторая — из **конца** списка.",
        "",
        "## 2. Использованные веса и гиперпараметры",
        "",
        f"- Генератор: `{args.weights_g}`",
        f"- Дискриминатор: `{args.weights_d}`",
        "- Длина клипа: 3 кадра; масштаб SR: x2.",
        "- Классификация по логиту: для **реального** клипа считается верным ответ, если `logit_real > 0` (т.е. `sigmoid(logit) > 0.5`). Для **фейка** — если `logit_fake < 0`.",
        "",
        "## 3. Результаты (агрегат)",
        "",
        f"- Число успешно обработанных видео (папок с ≥3 кадрами): **{total}**",
    ]
    if total:
        ar = total_real_ok / total
        af = total_fake_ok / total
        ab = total_both_ok / total
        lines.extend(
            [
                f"- Доля верных ответов на **реальных** клипах (порог `logit>0`): **{ar:.4f}** ({total_real_ok}/{total})",
                f"- Доля верных ответов на **фейковых** клипах (порог `logit<0`): **{af:.4f}** ({total_fake_ok}/{total})",
                f"- Доля случаев, когда **оба** ответа верны: **{ab:.4f}** ({total_both_ok}/{total})",
                f"- **Ранжирование** `logit_fake < logit_real`: **{rank_acc:.4f}** ({rank_ok}/{total})",
                "",
                "Если `accuracy_real≈0`, но `ranking_accuracy` заметно выше 0.5, вероятен **сдвиг калибровки** логитов на новом домене; порог 0 не следует трактовать как абсолютный критерий без калибровки.",
            ]
        )
    else:
        lines.append("- **Нет данных**: не найдено ни одной папки с тремя кадрами. Проверьте загрузку кадров.")

    lines.extend(
        [
            "",
            "## 4. Файлы с детализацией",
            "",
            f"- Покадровая таблица: `{csv_path}`",
            f"- Сводка: `{summary_path}`",
            "",
            "## 5. Как трактовать метрики",
            "",
            "**Дискриминатор.** Высокая доля `accuracy_real` означает, что сеть уверенно относит настоящие HR-тройки к классу «реальные». Высокая `accuracy_fake` означает, что подмена центра на SR генератором заметна для D. Если `accuracy_fake` низкая, генератор с точки зрения D слишком близок к распределению реальных клипов (или D слабо калиброван на out-of-distribution контент).",
            "",
            "**Генератор.** Низкий `logit_fake` при приемлемом визуальном качестве указывает на «обман» дискриминатора; высокий `logit_fake` (ложь классифицируется как реальность) говорит о том, что SR-центр для D неотличим от HR — это может быть как успех генератора, так и недочувствительность D на данном домене.",
            "",
            "## 6. Почему результаты могут отличаться от «идеальных» 100%",
            "",
            "Holdout-ролики из других срезов списка ID могут сильно отличаться по статистике от обучающей выборки (камера, шум, кодек, сцена). Дискриминатор обучался на клипах из **того же** пайплайна (LR через downscale с обучающих HR-кропов); на «диком» YouTube-контенте распределение иное — возможны смещения логитов.",
            "",
            "Используются только **первые три** извлеченных кадра каждого ролика: это быстрый протокол, но он не отражает всю динамику видео.",
            "",
            "## 7. Выводы",
            "",
        ]
    )
    if total:
        if rank_acc >= 0.75:
            d_verdict = "По метрике ранжирования дискриминатор **уверенно** отличает реальные клипы от подставленных центров."
        elif rank_acc >= 0.55:
            d_verdict = "По метрике ранжирования дискриминатор работает **умеренно**; полезна калибровка/адаптация на домене holdout."
        else:
            d_verdict = "По метрике ранжирования разделение **слабое**; D плохо обобщается на новый домен или требуется пересмотр обучения D."

        mean_margin = sum(float(r["logit_real"]) - float(r["logit_fake"]) for r in rows) / total
        if mean_margin > 0.25:
            g_verdict = f"В среднем SR-центр снижает логит относительно HR (средний margin `real−fake` = **{mean_margin:.3f}**): подмена для D в среднем **заметна**."
        elif mean_margin < -0.05:
            g_verdict = "В среднем SR-центр **не снижает** логит относительно HR: генератор может быть близок к HR в пространстве D или D нестабилен на домене."
        else:
            g_verdict = "Средний margin между реальным и фейковым логитом **близок к нулю**: сигнал слабый, нужен разбор по CSV и дополнительные метрики."

        lines.extend([d_verdict, "", g_verdict])
    else:
        lines.append("Данных для выводов недостаточно.")

    if not args.skip_report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote {report_path}")

    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
