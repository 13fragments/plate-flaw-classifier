"""Train Phase 1 single-cutout CNNs (fixed 26,273-param backbone x 3 seeds).

Variants:
  - replay: clean pipeline (deterministic border-annulus norm, screened refs, 60" matched
            isolation, per-epoch star resampling, independent per-sample D4 augs) on train_a..h only.
  - full:   identical clean pipeline on train_a..h + round1_train_add (22 fields).

Usage:
  uv run --index https://download.pytorch.org/whl/cpu --with numpy --with scipy --with torch \\
      --with scikit-learn --with joblib python3 train_phase1.py [replay|full]
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data_set import DATA, FLAW, STAR
from preprocessing import normalize_patch_i8
from train import network

OUT_ROOT = DATA / "phase1"
EPOCHS = 12
BATCH = 256
LR = 3e-3
WEIGHT_DECAY = 1e-2
MIN_STARS_BIN = 5


def load_split_fields(split_dirs):
    """Load compact field .npz files and pre-normalize patches deterministically."""
    items = []
    for sd in split_dirs:
        for path in sorted((OUT_ROOT / "fields" / sd).glob("*.npz")):
            z = np.load(path, allow_pickle=False)
            meta = json.loads(str(z["meta_json"]))
            p_i8 = z["patches_i8"] if "patches_i8" in z else normalize_patch_i8(z["patches"])
            items.append({
                "name": path.stem,
                "split": sd,
                "meta": meta,
                "plate_idx": z["plate_idx"],
                "plate_ids": z["plate_ids"],
                "stations": z["stations"],
                "patches_i8": p_i8,  # int8 (N, 32, 32), 4x less RAM
                "label": z["label"],
                "iso20": z["iso20"],
                "iso60": z["iso60"],
                "mag_auto": z["mag_auto"],
                "w20": z["w20"],
                "w60": z["w60"],
            })
    return items


def build_plate_pools(field_items, iso_key="iso60"):
    """Pre-index per-plate, per-0.5-mag-bin flaw and star indices for exact matched resampling."""
    pools = []
    station_flaws = Counter()
    total_flaws, total_stars_avail = 0, 0
    for f in field_items:
        pidx = f["plate_idx"]
        lbl = f["label"]
        iso = f[iso_key]
        step = np.floor(np.nan_to_num(f["mag_auto"], nan=99.0) / 0.5).astype(int)
        x_i8 = f["patches_i8"]
        for p in range(len(f["plate_ids"])):
            m_p = pidx == p
            bins = []
            for b in np.unique(step[m_p]):
                fm = np.flatnonzero(m_p & (step == b) & (lbl == FLAW) & iso)
                sm = np.flatnonzero(m_p & (step == b) & (lbl == STAR) & iso)
                if len(fm) > 0 and len(sm) >= MIN_STARS_BIN:
                    bins.append((fm, sm))
                    total_flaws += len(fm)
                    total_stars_avail += len(sm)
                    station_flaws[int(f["stations"][p])] += len(fm)
            if bins:
                pools.append({"x": x_i8, "bins": bins, "station": int(f["stations"][p]), "field": f["name"]})
    return pools, {"plates": len(pools), "flaws_per_epoch": total_flaws, "unique_stars_pool": total_stars_avail,
                   "flaws_by_station": {str(k): v for k, v in sorted(station_flaws.items())}}


def sample_epoch_arrays(pools, rng):
    """Draw one exact brightness-matched balanced epoch (all flaws + freshly resampled stars)."""
    xs, ys = [], []
    for p in pools:
        x_src = p["x"]
        f_list, s_list = [], []
        for fm, sm in p["bins"]:
            f_list.append(fm)
            replace = len(sm) < len(fm)
            s_list.append(rng.choice(sm, len(fm), replace=replace))
        fi = np.concatenate(f_list)
        si = np.concatenate(s_list)
        xs.append(x_src[fi])
        ys.append(np.zeros(len(fi), dtype="float32"))
        xs.append(x_src[si])
        ys.append(np.ones(len(si), dtype="float32"))
    return np.concatenate(xs), np.concatenate(ys)


def augment_d4_independent(x, g):
    """Apply exact independent per-sample D4 dihedral symmetries (4 rotations x 2 flips)."""
    # x: (B, 1, 32, 32) float32; g: torch.Generator
    sym = torch.randint(0, 8, (len(x),), generator=g, device=x.device)
    out = x.clone()
    for code in range(1, 8):
        m = sym == code
        if not m.any():
            continue
        sub = x[m]
        k = code % 4
        if k:
            sub = torch.rot90(sub, k, (2, 3))
        if code >= 4:
            sub = sub.flip(2)
        out[m] = sub
    return out.contiguous(memory_format=torch.channels_last)


def predict_norm(model, patches_arr, batch_size=512):
    model.eval()
    is_i8 = patches_arr.dtype == np.int8
    outs = []
    with torch.inference_mode():
        for i in range(0, len(patches_arr), batch_size):
            chunk = patches_arr[i:i + batch_size]
            if is_i8:
                chunk = chunk.astype("float32") / 16.0
            xb = torch.from_numpy(chunk)[:, None].to(memory_format=torch.channels_last)
            outs.append(model(xb).numpy()[:, 0])
    return np.concatenate(outs)


def quick_dev_fpr90(model, dev_items, iso_key="iso60"):
    w_key = "w60" if iso_key == "iso60" else "w20"
    w_all, f_all, s_all = [], [], []
    for f in dev_items:
        s = predict_norm(model, f["patches_i8"])
        w_all.append(f[w_key])
        f_all.append((f["label"] == FLAW) & f[iso_key])
        s_all.append(s)
    w = np.concatenate(w_all)
    flaw = np.concatenate(f_all)
    s = np.concatenate(s_all)
    order = np.argsort(-s)
    thr = float(s[order][min(np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.90), len(s) - 1)])
    return float((flaw & (s >= thr)).sum() / max(flaw.sum(), 1)), thr


def fit_seed(pools, dev_items, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(20261217 + seed * 1000)
    g = torch.Generator().manual_seed(seed)
    model = network().to(memory_format=torch.channels_last)

    # Probe exact epoch size for OneCycleLR total steps
    x0, _ = sample_epoch_arrays(pools, np.random.default_rng(seed))
    steps_per_epoch = len(x0) // BATCH
    del x0
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=EPOCHS * steps_per_epoch)
    history = []

    for epoch in range(EPOCHS):
        t0 = time.time()
        x_i8, y_np = sample_epoch_arrays(pools, rng)
        perm = rng.permutation(len(y_np))[:steps_per_epoch * BATCH]
        x_i8 = x_i8[perm]
        y_t = torch.from_numpy(y_np[perm])
        model.train()
        total_loss = 0.0
        for i in range(0, len(perm), BATCH):
            xb = torch.from_numpy(x_i8[i:i + BATCH].astype("float32") / 16.0)[:, None]
            xb = augment_d4_independent(xb, g)
            yb = y_t[i:i + BATCH]
            loss = nn.functional.binary_cross_entropy_with_logits(model(xb)[:, 0], yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
        mean_loss = total_loss / steps_per_epoch
        dt = time.time() - t0
        if (epoch + 1) % 3 == 0 or epoch == EPOCHS - 1:
            fpr60, thr60 = quick_dev_fpr90(model, dev_items, "iso60") if dev_items else (float("nan"), float("nan"))
            fpr20, _ = quick_dev_fpr90(model, dev_items, "iso20") if dev_items else (float("nan"), float("nan"))
            row = {"epoch": epoch + 1, "loss": round(mean_loss, 4), "dev_fpr90_iso60": round(fpr60, 4),
                   "dev_fpr90_iso20": round(fpr20, 4), "thr60": round(thr60, 4), "sec": round(dt, 1)}
            history.append(row)
            print(f"  seed {seed} ep {epoch+1:2d}/{EPOCHS} loss={mean_loss:.4f} dev_fpr90(60\"/20\")={fpr60:.4f}/{fpr20:.4f} ({dt:.0f}s)", flush=True)
    return model.state_dict(), history


if __name__ == "__main__":
    torch.set_num_threads(4)
    variant = sys.argv[1] if len(sys.argv) > 1 else "replay"
    assert variant in ("replay", "full"), variant

    # Parity assertion before any training step
    dummy = np.random.default_rng(0).integers(5000, 45000, size=(8, 32, 32), dtype="uint16")
    dummy[0] = 20000
    assert np.array_equal(normalize_patch_i8(dummy[0]), normalize_patch_i8(dummy)[0])
    assert np.array_equal(normalize_patch_i8(dummy[3]), normalize_patch_i8(dummy)[3])

    train_splits = ["legacy_train"] if variant == "replay" else ["legacy_train", "round1_train_add"]
    dev_splits = ["dev_expanded"] if (OUT_ROOT / "fields" / "dev_expanded").exists() and list((OUT_ROOT / "fields" / "dev_expanded").glob("*.npz")) else ["legacy_eval"]
    print(f"Loading train splits={train_splits}, dev={dev_splits}...", flush=True)
    train_items = load_split_fields(train_splits)
    dev_items = load_split_fields(dev_splits)
    if dev_splits == ["legacy_eval"]:
        dev_items = [d for d in dev_items if d["name"] == "development"]

    pools, pool_stats = build_plate_pools(train_items, iso_key="iso20")
    params = sum(p.numel() for p in network().parameters())
    print(f"Variant={variant} params={params} pool={json.dumps(pool_stats)}", flush=True)

    out_dir = OUT_ROOT / "models" / f"phase1_{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"variant": variant, "parameters": params, "train_splits": train_splits, "dev_splits": dev_splits,
           "pool_stats": pool_stats, "seeds": {}}

    for seed in range(3):
        t0 = time.time()
        weights, hist = fit_seed(pools, dev_items, seed)
        torch.save(weights, out_dir / f"network_{seed}.pt")
        log["seeds"][str(seed)] = {"history": hist, "total_sec": round(time.time() - t0, 1)}

    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"Saved {variant} weights and train_log.json -> {out_dir}", flush=True)
