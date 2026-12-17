"""Train Phase 2 plate-aware local optical context CNN (27,569 params x 3 seeds = 82,707 total).

Input per detection:
  - 3-channel 32x32 image: [normalized_cutout, local_psf_template, normalized_cutout - local_psf_template]
    (joint D4 rotations/flips applied identically across all 3 channels)
  - 9 dimensionless plate-relative local-PSF z-scores (features_psf[:, 13:22] / 5.0),
    excluding all raw survey-specific units for zero-shot cross-archive transfer.

Trains on the exact same 22-field iso20 matched pool and 12-epoch schedule as Phase 1.
"""
import copy
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data_set import DATA, FLAW, STAR
from preprocessing import normalize_patch_i8
from train_phase1 import OUT_ROOT, augment_d4_independent

EPOCHS = 12
BATCH = 256
LR = 3e-3
WEIGHT_DECAY = 1e-2
MIN_STARS_BIN = 5


class PlateAwareNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a, b, stride):
            return [
                nn.Conv2d(a, a, 3, stride, 1, groups=a, bias=False), nn.BatchNorm2d(a), nn.ReLU(),
                nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
            ]
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 24, 3, 1, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(),
            *block(24, 48, 2), *block(48, 64, 1), *block(64, 96, 2), *block(96, 128, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.psf_mlp = nn.Sequential(nn.Linear(9, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(128 + 24, 1))

    def forward(self, x_img, x_z):
        v = self.cnn(x_img)
        t = self.psf_mlp(x_z)
        return self.head(torch.cat([v, t], dim=1))[:, 0]


def load_phase2_fields(split_dirs):
    items = []
    for sd in split_dirs:
        for path in sorted((OUT_ROOT / "fields" / sd).glob("*.npz")):
            z = np.load(path, allow_pickle=False)
            fp = z["features_psf"]
            assert fp.shape[1] == 22, fp.shape
            z9 = np.clip(np.nan_to_num(fp[:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0
            items.append({
                "name": path.stem,
                "split": sd,
                "meta": json.loads(str(z["meta_json"])),
                "plate_idx": z["plate_idx"],
                "plate_ids": z["plate_ids"],
                "stations": z["stations"],
                "patches_i8": z["patches_i8"],
                "psf_grids": z["psf_grids"],   # (P, 6, 6, 5, 32, 32) int8
                "grid_cell": z["grid_cell"],   # (N, 3) int16 -> (gy, gx, mb)
                "z9": z9,                      # (N, 9) float32
                "label": z["label"],
                "iso20": z["iso20"],
                "iso60": z["iso60"],
                "mag_auto": z["mag_auto"],
                "w20": z["w20"],
                "w60": z["w60"],
            })
    return items


def build_phase2_pools(field_items, iso_key="iso20"):
    pools = []
    station_flaws = Counter()
    total_flaws, total_stars = 0, 0
    for f in field_items:
        pidx = f["plate_idx"]
        lbl = f["label"]
        iso = f[iso_key]
        step = np.floor(np.nan_to_num(f["mag_auto"], nan=99.0) / 0.5).astype(int)
        for p in range(len(f["plate_ids"])):
            m_p = pidx == p
            bins = []
            for b in np.unique(step[m_p]):
                fm = np.flatnonzero(m_p & (step == b) & (lbl == FLAW) & iso)
                sm = np.flatnonzero(m_p & (step == b) & (lbl == STAR) & iso)
                if len(fm) > 0 and len(sm) >= MIN_STARS_BIN:
                    bins.append((fm, sm))
                    total_flaws += len(fm)
                    total_stars += len(sm)
                    station_flaws[int(f["stations"][p])] += len(fm)
            if bins:
                pools.append({
                    "patches_i8": f["patches_i8"],
                    "psf_grid": f["psf_grids"][p],  # (6, 6, 5, 32, 32) int8
                    "grid_cell": f["grid_cell"],
                    "z9": f["z9"],
                    "bins": bins,
                })
    return pools, {"plates": len(pools), "flaws_per_epoch": total_flaws, "unique_stars_pool": total_stars,
                   "flaws_by_station": {str(k): v for k, v in sorted(station_flaws.items())}}


def sample_epoch_phase2(pools, rng):
    """Draw one exact brightness-matched balanced epoch with paired local PSF templates & z9."""
    p_list, r_list, z_list, y_list = [], [], [], []
    for p in pools:
        f_idx, s_idx = [], []
        for fm, sm in p["bins"]:
            f_idx.append(fm)
            s_idx.append(rng.choice(sm, len(fm), replace=len(sm) < len(fm)))
        fi = np.concatenate(f_idx)
        si = np.concatenate(s_idx)
        both = np.concatenate([fi, si])
        gc = p["grid_cell"][both]
        p_list.append(p["patches_i8"][both])
        r_list.append(p["psf_grid"][gc[:, 0], gc[:, 1], gc[:, 2]])
        z_list.append(p["z9"][both])
        y_list.append(np.concatenate([np.zeros(len(fi), dtype="float32"), np.ones(len(si), dtype="float32")]))
    return np.concatenate(p_list), np.concatenate(r_list), np.concatenate(z_list), np.concatenate(y_list)


def fuse_model_for_inference(model):
    """Fold Conv2d+BatchNorm2d pairs for exact inference speedup (zero weight/output change)."""
    mc = copy.deepcopy(model).eval()
    seq, fused, i = list(mc.cnn), [], 0
    while i < len(seq):
        if i + 1 < len(seq) and isinstance(seq[i], nn.Conv2d) and isinstance(seq[i + 1], nn.BatchNorm2d):
            fused.append(nn.utils.fusion.fuse_conv_bn_eval(seq[i], seq[i + 1]))
            i += 2
        else:
            fused.append(seq[i])
            i += 1
    mc.cnn = nn.Sequential(*fused)
    return mc.to(memory_format=torch.channels_last).eval()


def make_3ch_batch(patch_i8, ref_i8):
    c0 = patch_i8.astype("float32") / 16.0
    c1 = ref_i8.astype("float32") / 16.0
    c2 = c0 - c1
    return torch.from_numpy(np.stack([c0, c1, c2], axis=1))


def predict_phase2_field(model, f, batch_size=512):
    model.eval()
    p_f = f["patches_i8"].astype("float32") * (1.0 / 16.0)
    g_f = f["psf_grids"].astype("float32") * (1.0 / 16.0)
    pidx = f["plate_idx"]
    gc = f["grid_cell"]
    z9 = f["z9"]
    xb_buf = torch.empty((batch_size, 3, 32, 32), dtype=torch.float32, memory_format=torch.channels_last)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(p_f), batch_size):
            j = min(i + batch_size, len(p_f))
            bs = j - i
            xb = xb_buf[:bs]
            ref = g_f[pidx[i:j], gc[i:j, 0], gc[i:j, 1], gc[i:j, 2]]
            ct = torch.from_numpy(p_f[i:j])
            rt = torch.from_numpy(ref)
            xb[:, 0].copy_(ct)
            xb[:, 1].copy_(rt)
            torch.sub(ct, rt, out=xb[:, 2])
            zb = torch.from_numpy(z9[i:j])
            outs.append(model(xb, zb).numpy())
    return np.concatenate(outs)


def quick_dev_fpr90(model, dev_items, iso_key="iso20"):
    w_key = "w60" if iso_key == "iso60" else "w20"
    w_all, f_all, s_all = [], [], []
    for f in dev_items:
        s_all.append(predict_phase2_field(model, f))
        w_all.append(f[w_key])
        f_all.append((f["label"] == FLAW) & f[iso_key])
    w, fl, s = np.concatenate(w_all), np.concatenate(f_all), np.concatenate(s_all)
    order = np.argsort(-s)
    thr = float(s[order][min(np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.90), len(s) - 1)])
    return float((fl & (s >= thr)).sum() / max(fl.sum(), 1)), thr


def fit_seed(pools, dev_items, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(20261217 + seed * 1000)
    g = torch.Generator().manual_seed(seed)
    model = PlateAwareNetwork().to(memory_format=torch.channels_last)

    p0, _, _, y0 = sample_epoch_phase2(pools, np.random.default_rng(seed))
    steps_per_epoch = len(y0) // BATCH
    del p0, y0
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_per_epoch)
    history = []

    for epoch in range(EPOCHS):
        t0 = time.time()
        p_i8, r_i8, z9, y_np = sample_epoch_phase2(pools, rng)
        perm = rng.permutation(len(y_np))[:steps_per_epoch * BATCH]
        p_i8, r_i8, z9, y_t = p_i8[perm], r_i8[perm], z9[perm], torch.from_numpy(y_np[perm])
        model.train()
        total_loss = 0.0
        for i in range(0, len(perm), BATCH):
            xb = make_3ch_batch(p_i8[i:i + BATCH], r_i8[i:i + BATCH])
            xb = augment_d4_independent(xb, g)
            zb = torch.from_numpy(z9[i:i + BATCH])
            yb = y_t[i:i + BATCH]
            loss = nn.functional.binary_cross_entropy_with_logits(model(xb, zb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            total_loss += float(loss.item())
        mean_loss = total_loss / steps_per_epoch
        dt = time.time() - t0
        if (epoch + 1) % 3 == 0 or epoch == EPOCHS - 1:
            fpr60, _ = quick_dev_fpr90(model, dev_items, "iso60")
            fpr20, thr20 = quick_dev_fpr90(model, dev_items, "iso20")
            row = {"epoch": epoch + 1, "loss": round(mean_loss, 4), "dev_fpr90_iso60": round(fpr60, 4),
                   "dev_fpr90_iso20": round(fpr20, 4), "thr20": round(thr20, 4), "sec": round(dt, 1)}
            history.append(row)
            print(f"  seed {seed} ep {epoch+1:2d}/{EPOCHS} loss={mean_loss:.4f} dev_fpr90(60\"/20\")={fpr60:.4f}/{fpr20:.4f} ({dt:.0f}s)", flush=True)
    return model.state_dict(), history


if __name__ == "__main__":
    torch.set_num_threads(4)
    # Parity & equivariance self-test before training
    m_test = PlateAwareNetwork().to(memory_format=torch.channels_last).eval()
    params = sum(p.numel() for p in m_test.parameters())
    assert params * 3 < 100000, f"param cap exceeded: {params * 3}"
    rng0 = np.random.default_rng(0)
    dp = rng0.integers(-100, 100, size=(5, 32, 32), dtype="int8")
    dr = rng0.integers(-100, 100, size=(5, 32, 32), dtype="int8")
    dz = rng0.standard_normal((5, 9)).astype("float32")
    with torch.inference_mode():
        b_out = m_test(make_3ch_batch(dp, dr).to(memory_format=torch.channels_last), torch.from_numpy(dz)).numpy()
        s_out = m_test(make_3ch_batch(dp[2:3], dr[2:3]).to(memory_format=torch.channels_last), torch.from_numpy(dz[2:3])).numpy()[0]
    assert abs(float(b_out[2]) - float(s_out)) < 1e-5, (b_out[2], s_out)
    # Verify joint D4 preserves c2 == c0 - c1 identically
    xb_aug = augment_d4_independent(make_3ch_batch(dp, dr), torch.Generator().manual_seed(42))
    assert float((xb_aug[:, 2] - (xb_aug[:, 0] - xb_aug[:, 1])).abs().max()) < 1e-6

    train_items = load_phase2_fields(["legacy_train", "round1_train_add"])
    dev_items = load_phase2_fields(["dev_expanded"])
    pools, pool_stats = build_phase2_pools(train_items, iso_key="iso20")
    print(f"Phase 2 plate-aware params={params} (x3={params*3}) pool={json.dumps(pool_stats)}", flush=True)

    out_dir = OUT_ROOT / "models" / "phase2_plate_aware"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"variant": "phase2_plate_aware", "parameters_per_net": params, "total_parameters": params * 3,
           "pool_stats": pool_stats, "seeds": {}}

    for seed in range(3):
        t0 = time.time()
        weights, hist = fit_seed(pools, dev_items, seed)
        torch.save(weights, out_dir / f"network_{seed}.pt")
        log["seeds"][str(seed)] = {"history": hist, "total_sec": round(time.time() - t0, 1)}

    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"Saved phase2_plate_aware weights -> {out_dir}", flush=True)
