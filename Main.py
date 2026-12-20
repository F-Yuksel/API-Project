"""Score the preprocessed test set with AASIST and report EER per attack and condition.

Evaluates every model in MODELS on DATA and saves each model's results in its
own folder: OUT/<model name>/scores.csv and OUT/<model name>/eer.csv.
Expects DATA/<group>/<condition>/*.flac, with one group called "bonafide".
"""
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

DATA = Path("Data/testing")
CONFIG = Path("config/AASIST.conf")
MODELS = {
    "baseline": Path("models/weights/AASIST.pth"),
    "finetuned_noise": Path("rmodels/weights/aasist_finetuned_noise.pth"),
    "finetuned_compression": Path("models/weights/aasist_finetuned_compression.pth"),
    "finetuned_noise_and_compression": Path(
        "models/weights/aasist_finetuned_noise_and_compression.pth"),
}  # Change this if you trained the model yourself. The baseline should remain the same file in that case.
CONDITIONS = None     # None = every condition folder found, or e.g. ["clean", "noise"]
OUT = Path("results_testing")
BATCH_SIZE = 24
WORKERS = 4


class AudioFiles(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x, sr = sf.read(self.files[i], dtype="float32")
        return torch.from_numpy(pad(x).copy())


def score(model, files, device, desc):
    loader = DataLoader(AudioFiles(files), batch_size=BATCH_SIZE, num_workers=WORKERS)
    out = []
    with torch.no_grad():
        for x in tqdm(loader, desc=desc):
            out.append(model(x.to(device))[1][:, 1].cpu().numpy())
    return np.concatenate(out)


def evaluate(model, name, groups, attacks, conditions, device):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    table = []
    with open(out / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "group", "file", "score"])
        for cond in conditions:
            scores, names = {}, {}
            for g in groups:
                files = sorted((DATA / g / cond).glob("*.flac"))
                scores[g] = score(model, files, device, f"[{name}] {cond}/{g}")
                names[g] = {x.name for x in files}
                writer.writerows([cond, g, x.name, s] for x, s in zip(files, scores[g]))
            for g in groups:
                n_clean = len(list((DATA / g / "clean").glob("*.flac")))
                if len(names[g]) != n_clean:
                    print(f"WARNING: {cond}/{g} has {len(names[g])} files, clean has {n_clean}")
            row = {a: 100 * compute_eer(scores["bonafide"], scores[a])[0] for a in attacks}
            row["pooled"] = 100 * compute_eer(
                scores["bonafide"], np.concatenate([scores[a] for a in attacks]))[0]
            table.append((cond, row))

    cols = attacks + ["pooled"]
    with open(out / "eer.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition"] + cols)
        for cond, row in table:
            writer.writerow([cond] + [round(row[c], 4) for c in cols])


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    with open(CONFIG) as f:
        cfg = json.load(f)

    groups = sorted(d.name for d in DATA.iterdir() if d.is_dir())
    attacks = [g for g in groups if g != "bonafide"]
    if "bonafide" not in groups:
        raise FileNotFoundError(f"No 'bonafide' folder under {DATA}")
    conditions = sorted(d.name for d in (DATA / "bonafide").iterdir() if d.is_dir())

    # Check everything exists before spending time scoring
    for cond in conditions:
        missing = [g for g in groups if not (DATA / g / cond).is_dir()]
        if missing:
            raise FileNotFoundError(f"No '{cond}' folder for: {missing}")
    for name, weights in MODELS.items():
        if not weights.is_file():
            raise FileNotFoundError(f"Weights for '{name}' not found: {weights}")

    print("Conditions:", ", ".join(conditions))
    for name, weights in MODELS.items():
        model = import_module("models." + cfg["model_config"]["architecture"]).Model(cfg["model_config"])
        model.load_state_dict(torch.load(weights, map_location=device))
        model.to(device).eval()
        evaluate(model, name, groups, attacks, conditions, device)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()