"""Score the preprocessed test set with AASIST and report EER per attack and condition.

Expects <data>/<group>/<condition>/*.flac, with one group called "bonafide".
Usage: python evaluate.py --data /path/to/Data/testing
"""
import argparse
import csv
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data_utils import pad
from evaluation import compute_eer


class AudioFiles(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x, sr = sf.read(self.files[i], dtype="float32")
        return torch.from_numpy(pad(x).copy())


def score(model, files, device, batch_size, workers, desc):
    loader = DataLoader(AudioFiles(files), batch_size=batch_size, num_workers=workers)
    out = []
    with torch.no_grad():
        for x in tqdm(loader, desc=desc):
            out.append(model(x.to(device))[1][:, 1].cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--config", default="AASIST.conf")
    p.add_argument("--weights", help="default: model_path from the config")
    p.add_argument("--conditions", nargs="+", help="default: every condition found")
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="files per folder, for a quick test")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    cfg = json.load(open(args.config))
    model = import_module("models." + cfg["model_config"]["architecture"]).Model(cfg["model_config"])
    model.load_state_dict(torch.load(args.weights or cfg["model_path"], map_location=device))
    model.to(device).eval()

    groups = sorted(d.name for d in args.data.iterdir() if d.is_dir())
    attacks = [g for g in groups if g != "bonafide"]
    conditions = args.conditions or sorted(d.name for d in (args.data / "bonafide").iterdir() if d.is_dir())

    args.out.mkdir(parents=True, exist_ok=True)
    table = []
    with open(args.out / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "group", "file", "score"])
        for cond in conditions:
            scores, names = {}, {}
            for g in groups:
                files = sorted((args.data / g / cond).glob("*.flac"))[:args.limit]
                scores[g] = score(model, files, device, args.batch_size, args.workers, f"{cond}/{g}")
                names[g] = {x.name for x in files}
                writer.writerows([cond, g, x.name, s] for x, s in zip(files, scores[g]))
            # A half-finished preprocessing run would make conditions incomparable
            for g in groups:
                n_clean = len(list((args.data / g / "clean").glob("*.flac"))[:args.limit])
                if len(names[g]) != n_clean:
                    print(f"WARNING: {cond}/{g} has {len(names[g])} files, clean has {n_clean}")
            row = {a: 100 * compute_eer(scores["bonafide"], scores[a])[0] for a in attacks}
            row["pooled"] = 100 * compute_eer(
                scores["bonafide"], np.concatenate([scores[a] for a in attacks]))[0]
            table.append((cond, row))

    cols = attacks + ["pooled"]
    print("\nEER (%), lower is better")
    print(f"{'condition':<14}" + "".join(f"{c:>9}" for c in cols))
    with open(args.out / "eer.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition"] + cols)
        for cond, row in table:
            print(f"{cond:<14}" + "".join(f"{row[c]:9.2f}" for c in cols))
            writer.writerow([cond] + [round(row[c], 4) for c in cols])


if __name__ == "__main__":
    main()