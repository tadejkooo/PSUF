"""Patient-level evaluation under Gaussian perturbations of processed CT slices."""

import csv
import json
from pathlib import Path

import numpy as np


def add_noise(images, sigma, rng):
    """Use one independent normal deviate per pixel and preserve the original zeros."""
    if sigma < 0:
        raise ValueError("Standardni odklon mora biti nenegativen.")
    if sigma == 0:
        return images
    noise = rng.standard_normal(images.shape, dtype=np.float32)
    return np.clip(images + np.float32(sigma) * noise * (images != 0), 0, 1)


def evaluate_noise(net, data_dir, threshold, levels, seeds, local_dir):
    """Repeat the same random patterns at each sigma for a paired comparison."""
    import torch
    from sklearn.metrics import roc_auc_score
    from .datareader import DataReader

    if not levels or levels[0] != 0 or any(s <= 0 for s in levels[1:]) or not seeds:
        raise ValueError("Prva jakost mora biti nič, sledijo pozitivne jakosti in vsaj eno seme.")
    data_dir = Path(data_dir)
    info = json.loads((data_dir / "test_info.json").read_text())
    dataset = DataReader(data_dir, info)
    labels = np.array([label for _, label in info[::10]])
    assert len(labels) == len({path.rsplit("_slice_", 1)[0] for path, _ in info})
    for start in range(0, len(info), 10):
        group = info[start:start + 10]
        assert len({path for path, _ in group}) == 10
        assert len({(path.rsplit("_slice_", 1)[0], y) for path, y in group}) == 1

    local_dir.mkdir(parents=True, exist_ok=True)
    net.cpu().eval().to(memory_format=torch.channels_last)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    @torch.inference_mode()
    def predict(sigma, seed):
        rng = np.random.default_rng(seed)
        scores = []
        for start in range(0, len(info), 10):
            images = np.stack([dataset[j][0] for j in range(start, start + 10)])
            perturbed = add_noise(images, sigma, rng)
            x = torch.from_numpy(perturbed)
            scores.append(net(x).sigmoid().numpy().mean())
        return np.array(scores)

    rows = []
    for sigma in levels:
        for seed in ([0] if sigma == 0 else seeds):
            scores = predict(sigma, seed)
            if sigma == 0:
                baseline = scores
            pred = scores >= threshold
            row = dict(sigma=sigma, seed=seed, auc=roc_auc_score(labels, scores),
                       accuracy=np.mean(pred == labels), sensitivity=pred[labels == 1].mean(),
                       specificity=1 - pred[labels == 0].mean(),
                       changed=int(np.sum(pred != (baseline >= threshold))),
                       mean_abs_change=np.abs(scores - baseline).mean())
            rows.append(row)
            np.savez(local_dir / f"sigma_{sigma:g}_seed_{seed}.npz", scores=scores, labels=labels)
            print(f"σ = {sigma:.3f}   seme {seed:2d}   AUC = {row['auc']:.4f}   "
                  f"točnost = {row['accuracy']:.1%}   spremembe razreda = {row['changed']}", flush=True)
    return rows


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_rows(path):
    with path.open(encoding="utf-8") as file:
        return [{k: int(v) if k in {"seed", "changed"} else float(v)
                 for k, v in row.items()} for row in csv.DictReader(file)]
