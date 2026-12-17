"""Train the variants of the improvement plan and compare the flaws that pass when 90% of the stars stay.

usage: python3 compare_variants.py <single|reference|reference_wide|single_more|reference_more|reference_wide_more> ...
Each run stores its scores in data/practice/scores, so a second start continues the work. The script always prints the table of all finished variants.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from build_practice_set import PRACTICE
from data_set import DATA, FLAW, STAR

EPOCHS, BATCH, SEEDS, KEEP = 12, 256, 2, 0.9
TRAINING = tuple(f"train_{x}" for x in "abcdefgh")
VARIANTS = {"single": (1, 1.0), "reference": (2, 1.0), "reference_wide": (2, 1.5)}  # image channels, and width
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SCORES = DATA / "practice" / "scores"


def network(channels, width):
    a, b, c, d, e = (int(round(n * width / 8)) * 8 for n in (24, 48, 64, 96, 128))

    def block(i, o, stride):
        return [nn.Conv2d(i, i, 3, stride, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(nn.Conv2d(channels, a, 3, 1, 1, bias=False), nn.BatchNorm2d(a), nn.ReLU(), *block(a, b, 2), *block(b, c, 1), *block(c, d, 2), *block(d, e, 2),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(e, 1))


def load(names):
    parts = [dict(np.load(DATA / "practice" / f"{n}.npz")) for n in names]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["field"] = np.concatenate([np.full(len(p["label"]), n) for n, p in zip(names, parts)])
    return out


def images(rows, channels, mask):
    stack = [rows["image"][mask], rows["reference"][mask]][:channels]
    return torch.from_numpy(np.stack(stack, 1).astype("float32") / 16)


def fit(data, target, seed, channels, width):
    torch.manual_seed(seed)
    model, data, target = network(channels, width).to(DEVICE), data.to(DEVICE), target.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-2)
    steps = len(data) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, EPOCHS * steps)
    for _ in range(EPOCHS):
        model.train()
        for batch in torch.randperm(len(data))[:steps * BATCH].split(BATCH):
            x = torch.rot90(data[batch.to(DEVICE)], int(torch.randint(4, (1,))), (2, 3))
            x = (x.flip(2) if torch.rand(1) < 0.5 else x).contiguous()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x)[:, 0], target[batch.to(DEVICE)])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()


def predict(model, data):
    with torch.inference_mode():
        return np.concatenate([model(x.to(DEVICE)).cpu().numpy()[:, 0] for x in data.split(2048)])


def run(name, training, practice):
    """Score the practice fields with one variant. With more data, each field gets networks that did not see it."""
    channels, width = VARIANTS[name.removesuffix("_more")]
    folds = [(f,) for f in PRACTICE] if name.endswith("_more") else [PRACTICE]
    for fold in folds:
        for seed in range(SEEDS):
            target = SCORES / f"{name}-{fold[0] if len(fold) == 1 else 'all'}-{seed}.npz"
            if target.exists():
                continue
            start, parts = time.time(), [(training, np.ones(len(training["label"]), bool))]
            if len(fold) == 1:
                parts.append((practice, practice["train"] & (practice["field"] != fold[0])))
            data = torch.cat([images(r, channels, m) for r, m in parts])
            label = torch.from_numpy(np.concatenate([r["label"][m] for r, m in parts]).astype("float32"))
            model = fit(data, label, seed, channels, width)
            chosen = np.isin(practice["field"], fold) & (practice["measure"] > 0)
            score = np.full(len(chosen), np.nan)
            score[chosen] = predict(model, images(practice, channels, chosen))
            np.savez_compressed(target, score=score)
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, target.with_suffix(".pt"))
            print(name, fold[0] if len(fold) == 1 else "all", "seed", seed, "cutouts", len(label), "parameters", sum(p.numel() for p in model.parameters()), round(time.time() - start), "s", flush=True)


def collect(name):
    """Return the mean score of the seeds, or nothing if a run is missing."""
    parts = []
    for seed in range(SEEDS):
        files = [SCORES / f"{name}-{f}-{seed}.npz" for f in (PRACTICE if name.endswith("_more") else ("all",))]
        if not all(f.exists() for f in files):
            return None
        s = np.stack([np.load(f)["score"] for f in files])
        parts.append(np.where(np.isnan(s).all(0), np.nan, np.nansum(s, axis=0)))
    return np.mean(parts, axis=0)


def passed(practice, score, keep=KEEP):
    """Find the flaws that pass when each field keeps the same share of its stars."""
    out = np.zeros(len(score), bool)
    for f in PRACTICE:
        star = np.flatnonzero((practice["field"] == f) & (practice["measure"] > 0) & (practice["label"] == STAR))
        order = star[np.argsort(-score[star])]
        total = np.cumsum(practice["measure"][order])
        limit = score[order][np.searchsorted(total / total[-1], keep)]
        out |= (practice["field"] == f) & (practice["measure"] > 0) & (practice["label"] == FLAW) & (score >= limit)
    return out


def table(practice, scores):
    base, random, report = passed(practice, scores["single"]), np.random.default_rng(0), {}
    plates = np.unique(practice["plate"])
    per = lambda x: np.array([x[practice["plate"] == p].sum() for p in plates])
    b, draws = per(base), random.integers(0, len(plates), (2000, len(plates)))
    for name, s in scores.items():
        x = passed(practice, s)
        v, ratio = per(x), None
        ratio = v[draws].sum(1) / b[draws].sum(1)
        report[name] = {"passed": int(x.sum()), "ratio": round(float(x.sum() / base.sum()), 3), "interval": [round(float(q), 3) for q in np.percentile(ratio, (2.5, 97.5))],
                        "fields": {f: int(x[practice["field"] == f].sum()) for f in PRACTICE}, "passed_at_95": int(passed(practice, s, 0.95).sum())}
        print(f"{name:26}", report[name], flush=True)
    return report


if __name__ == "__main__":
    SCORES.mkdir(parents=True, exist_ok=True)
    training, practice = load(TRAINING), load(PRACTICE)
    flaws = int(((practice["measure"] > 0) & (practice["label"] == FLAW)).sum())
    print("training cutouts", len(training["label"]), "practice flaws", flaws, "device", DEVICE, flush=True)
    for name in sys.argv[1:]:
        run(name, training, practice)
    catalog = SCORES / "catalog.npz"
    if not catalog.exists():
        simple = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(training["features"], training["label"])
        np.savez_compressed(catalog, score=simple.decision_function(practice["features"]))
    scores = {n: s for n in (*VARIANTS, *(f"{v}_more" for v in VARIANTS)) if (s := collect(n)) is not None}
    for n in ("single", "reference", "reference_wide"):
        if n in scores:
            scores[f"{n}_catalog"] = (scores[n] + np.load(catalog)["score"]) / 2
    scores["filter"] = practice["score"]
    report = {"practice_flaws": flaws, "keep": KEEP, "variants": table(practice, scores)}
    (Path(__file__).parent / "results" / "compare_variants.json").write_text(json.dumps(report, indent=1))
