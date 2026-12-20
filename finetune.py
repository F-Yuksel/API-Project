"""Finetune the model on each attack type by loading the original weights and retraining them on different degradation types.
The new weights are saved for each degradation type.
Expects DATA/<group>/<condition>/*.flac, with one group called "bonafide".
"""

import csv
import json
import random
from importlib import import_module
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data_utils import pad, pad_random
from evaluation import compute_eer

DATA = Path("Data/training")
CONFIG = Path("config/AASIST.conf")
WEIGHTS = Path("models/weights/AASIST.pth")
TRAIN_CONDITIONS = ["noise", "compression", "noise_and_compression"]
TEST_CONDITIONS = ["clean"] + TRAIN_CONDITIONS
OUT = Path("results")
RUN_BASELINE = False
TEST_FRAC = 0.2
EPOCHS = 5
LR = 1e-5
WEIGHT_DECAY = 1e-4
TRAIN_BATCH_SIZE = 8
BATCH_SIZE = 24
WORKERS = 4
SEED = 1210

class AudioFiles(Dataset):
    def __init__(self, files, labels=None, train=False):
        self.files, self.labels, self.train = files, labels, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x, _ = sf.read(self.files[i], dtype="float32")
        x = pad_random(x) if self.train else pad(x)
        x = torch.from_numpy(np.ascontiguousarray(x))
        return x if self.labels is None else (x, self.labels[i])


def load_model(cfg, weights, device):
    model = import_module("models." + cfg["model_config"]["architecture"]).Model(cfg["model_config"])
    model.load_state_dict(torch.load(weights, map_location=device))
    return model.to(device)


def split_names(data, groups, test_frac, seed):
    """Split utterance names per group into train / test, using the clean folder as reference."""
    rng = random.Random(seed)
    train, test = {}, {}
    for g in groups:
        names = sorted(p.name for p in (data / g / "clean").glob("*.flac"))
        rng.shuffle(names)
        n_test = round(len(names) * test_frac)
        test[g], train[g] = set(names[:n_test]), set(names[n_test:])
    return train, test


def train(model, files, labels, device):
    n = len(labels)
    n_bona = sum(labels)
    n_spoof = n - n_bona
    print(f"Training on {n} files ({n_bona} bonafide, {n_spoof} spoof)")

    loader = DataLoader(AudioFiles(files, labels, train=True), batch_size=TRAIN_BATCH_SIZE,
                        shuffle=True, num_workers=WORKERS, drop_last=n > TRAIN_BATCH_SIZE)
    weight = torch.tensor([n / (2 * n_spoof), n / (2 * n_bona)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS * len(loader))

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total, correct, seen = 0.0, 0, 0
        for x, y in tqdm(loader, desc=f"epoch {epoch}/{EPOCHS}"):
            x, y = x.to(device), y.to(device)
            logits = model(x)[1]
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        print(f"epoch {epoch}: loss {total / seen:.4f}, train acc {100 * correct / seen:.2f}%")
    model.eval()


def score(model, files, device, desc):
    if not files:
        return np.array([])
    loader = DataLoader(AudioFiles(files), batch_size=BATCH_SIZE, num_workers=WORKERS)
    out = []
    with torch.no_grad():
        for x in tqdm(loader, desc=desc):
            out.append(model(x.to(device))[1][:, 1].cpu().numpy())
    return np.concatenate(out)


def evaluate(model, groups, attacks, test_names, device, out, tag):
    model.eval()
    table = []
    with open(out / f"scores_{tag}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "group", "file", "score"])
        for cond in TEST_CONDITIONS:
            scores = {}
            for g in groups:
                files = sorted(p for p in (DATA / g / cond).glob("*.flac") if p.name in test_names[g])
                scores[g] = score(model, files, device, f"[{tag}] {cond}/{g}")
                writer.writerows([cond, g, x.name, s] for x, s in zip(files, scores[g]))
            row = {a: 100 * compute_eer(scores["bonafide"], scores[a])[0] for a in attacks}
            row["pooled"] = 100 * compute_eer(
                scores["bonafide"], np.concatenate([scores[a] for a in attacks]))[0]
            table.append((cond, row))

    cols = attacks + ["pooled"]
    with open(out / f"eer_{tag}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition"] + cols)
        for cond, row in table:
            writer.writerow([cond] + [round(row[c], 4) for c in cols])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def start_run(out, train_condition=None):
    """Make the output folder and record the settings used"""
    out.mkdir(parents=True, exist_ok=True)
    settings = {
        "data": DATA, "config": CONFIG, "weights": WEIGHTS,
        "train_condition": train_condition, "test_conditions": TEST_CONDITIONS,
        "test_frac": TEST_FRAC, "epochs": EPOCHS, "lr": LR,
        "weight_decay": WEIGHT_DECAY, "train_batch_size": TRAIN_BATCH_SIZE,
        "batch_size": BATCH_SIZE, "workers": WORKERS, "seed": SEED,
    }
    with open(out / "settings.json", "w") as f:
        json.dump({k: str(v) for k, v in settings.items()}, f, indent=1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    with open(CONFIG) as f:
        cfg = json.load(f)

    groups = sorted(d.name for d in DATA.iterdir() if d.is_dir())
    attacks = [g for g in groups if g != "bonafide"]
    if "bonafide" not in groups:
        raise FileNotFoundError(f"No 'bonafide' folder under {DATA}")

    # Check every folder exists before spending hours training
    for cond in TEST_CONDITIONS:
        missing = [g for g in groups if not (DATA / g / cond).is_dir()]
        if missing:
            raise FileNotFoundError(f"No '{cond}' folder for: {missing}")

    OUT.mkdir(parents=True, exist_ok=True)
    train_names, test_names = split_names(DATA, groups, TEST_FRAC, SEED)
    with open(OUT / "split.json", "w") as f:
        json.dump({g: {"train": sorted(train_names[g]), "test": sorted(test_names[g])}
                   for g in groups}, f, indent=1)

    if RUN_BASELINE:
        start_run(OUT / "baseline")
        evaluate(load_model(cfg, WEIGHTS, device), groups, attacks,
                 test_names, device, OUT / "baseline", "baseline")

    for cond in TRAIN_CONDITIONS:
        print(f"\n===== Fine-tuning on '{cond}' =====")
        out = OUT / cond
        start_run(out, cond)
        set_seed(SEED)

        files, labels = [], []
        for g in groups:
            for name in sorted(train_names[g]):
                path = DATA / g / cond / name
                if path.exists():
                    files.append(path)
                    labels.append(1 if g == "bonafide" else 0)

        model = load_model(cfg, WEIGHTS, device)
        train(model, files, labels, device)
        weights_path = out / f"aasist_finetuned_{cond}.pth"
        torch.save(model.state_dict(), weights_path)
        print("Saved", weights_path)

        evaluate(model, groups, attacks, test_names, device, out, f"finetuned_{cond}")

        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()