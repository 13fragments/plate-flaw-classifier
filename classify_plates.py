#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "onnxruntime>=1.18",
# ]
# ///
"""Classify star vs plate-flaw cutouts on Bamberg Southern Sky Patrol glass plates.

Zero-install CLI using the 3-seed fused ONNX ensemble (plate_flaw_bamberg_v1.onnx, 82,707 params).
Works from any empty directory with --example or on local .npz bundles / directories.

Examples:
  uv run https://huggingface.co/13fragments/plate-flaw-classifier/resolve/main/classify_plates.py --example --json
  uv run classify_plates.py path/to/bundle.npz --out predictions.json
  uv run classify_plates.py path/to/npz_dir/ --threshold 0.3446 --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO_ID = "13fragments/plate-flaw-classifier"
HF_BASE = f"https://huggingface.co/{REPO_ID}/resolve/main"
MODEL_NAME = "plate_flaw_bamberg_v1.onnx"
EXAMPLE_REL = "examples/bamberg_sample.npz"
DEFAULT_THRESHOLD = 0.3446
CACHE_DIR = Path.home() / ".cache" / "13fragments-plate-flaw-classifier"


def resolve_asset(explicit_path: str | None, rel_path: str) -> Path:
    """Resolve asset from explicit path, sibling of this script, or cached download from HF."""
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Asset not found: {p}")
        return p
    local_candidate = Path(__file__).resolve().parent / rel_path
    if local_candidate.exists():
        return local_candidate
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = CACHE_DIR / Path(rel_path).name
    if not cached.exists():
        url = f"{HF_BASE}/{rel_path}"
        req = urllib.request.Request(url, headers={"User-Agent": "plate-flaw-classifier-cli/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            tmp = cached.with_suffix(cached.suffix + ".tmp")
            tmp.write_bytes(resp.read())
            tmp.replace(cached)
    return cached


def normalize_patch_i8(patches: np.ndarray, floor: float = 1.0) -> np.ndarray:
    """Canonical deterministic per-cutout full-patch arcsinh normalization (int8 at 16x scale)."""
    arr = np.asarray(patches, dtype=np.float32)
    single = arr.ndim == 2
    if single:
        arr = arr[None]
    flat = arr.reshape(len(arr), -1)
    med = np.median(flat, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(flat - med), axis=1, keepdims=True)
    noise = np.maximum(mad, np.float32(floor))
    norm = np.clip(np.arcsinh((flat - med) / noise), -np.float32(8.0), np.float32(8.0))
    out = np.clip(np.rint(norm * 16.0), -127.0, 127.0).astype(np.int8).reshape(arr.shape)
    return out[0] if single else out


def load_bundle(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load an .npz bundle in either pre-paired or plate-grid format."""
    z = np.load(path, allow_pickle=False)
    if "patches_i8" in z:
        c0 = z["patches_i8"].astype(np.float32) * (1.0 / 16.0)
    elif "patches_u16" in z:
        c0 = normalize_patch_i8(z["patches_u16"]).astype(np.float32) * (1.0 / 16.0)
    else:
        raise ValueError(f"{path}: expected 'patches_i8' or 'patches_u16'")

    if "local_psf_i8" in z:
        c1 = z["local_psf_i8"].astype(np.float32) * (1.0 / 16.0)
    elif "psf_grids" in z and "grid_cell" in z:
        gc = z["grid_cell"]
        grids = z["psf_grids"]
        if grids.ndim == 6:
            pidx = z["plate_idx"]
            c1 = grids[pidx, gc[:, 0], gc[:, 1], gc[:, 2]].astype(np.float32) * (1.0 / 16.0)
        else:
            c1 = grids[gc[:, 0], gc[:, 1], gc[:, 2]].astype(np.float32) * (1.0 / 16.0)
    else:
        raise ValueError(f"{path}: expected 'local_psf_i8' or ('psf_grids', 'grid_cell')")

    if "z9" in z:
        z9 = z["z9"].astype(np.float32)
    elif "features_psf" in z:
        z9 = np.clip(np.nan_to_num(z["features_psf"][:, 13:22], nan=0.0), -15.0, 15.0).astype(np.float32) / 5.0
    else:
        raise ValueError(f"{path}: expected 'z9' or 'features_psf'")

    meta = {}
    for k in ("label", "mag_auto", "station", "plate_id"):
        if k in z:
            meta[k] = z[k]
    return c0, c1, z9, meta


def score_bundle(
    sess: ort.InferenceSession,
    c0: np.ndarray,
    c1: np.ndarray,
    z9: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    n = len(c0)
    out = np.empty(n, dtype=np.float32)
    buf = np.empty((batch_size, 3, 32, 32), dtype=np.float32)
    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        bs = j - i
        sub = buf[:bs]
        sub[:, 0] = c0[i:j]
        sub[:, 1] = c1[i:j]
        np.subtract(c0[i:j], c1[i:j], out=sub[:, 2])
        out[i:j] = sess.run(["logit"], {"image_3ch": sub, "z9": z9[i:j]})[0]
    return out


def collect_inputs(paths: list[str], use_example: bool, example_path: str | None) -> list[Path]:
    found: list[Path] = []
    if use_example:
        found.append(resolve_asset(example_path, EXAMPLE_REL))
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            found.extend(sorted(p.glob("*.npz")))
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"Input not found: {p}")
    if not found:
        raise SystemExit("Provide one or more .npz files/directories, or pass --example.")
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description="Score Bamberg glass-plate cutouts (star vs plate flaw) via ONNX.")
    ap.add_argument("inputs", nargs="*", help="Input .npz file(s) or directory containing .npz bundles.")
    ap.add_argument("--example", action="store_true", help="Fetch and score the real 200-cutout Bamberg Confirmation A sample.")
    ap.add_argument("--example-path", default=None, help="Override path to example .npz bundle.")
    ap.add_argument("--model", default=None, help="Path to plate_flaw_bamberg_v1.onnx (defaults to local or HF cache).")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help=f"Star logit cutoff (default: {DEFAULT_THRESHOLD}).")
    ap.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op CPU threads (default: 1).")
    ap.add_argument("--out", default=None, help="Write full JSON results to this file.")
    ap.add_argument("--json", action="store_true", help="Print JSON output to stdout.")
    args = ap.parse_args()

    input_files = collect_inputs(args.inputs, args.example, args.example_path)
    model_path = resolve_asset(args.model, MODEL_NAME)
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, args.threads)
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])

    results = []
    for path in input_files:
        t0 = time.perf_counter()
        c0, c1, z9, meta = load_bundle(path)
        logits = score_bundle(sess, c0, c1, z9)
        dt = time.perf_counter() - t0
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        pred_star = logits >= args.threshold

        rec: dict = {
            "file": str(path),
            "n_cutouts": int(len(logits)),
            "predicted_stars": int(pred_star.sum()),
            "predicted_flaws": int((~pred_star).sum()),
            "threshold_logit": args.threshold,
            "seconds": round(dt, 4),
            "cutouts_per_sec": round(len(logits) / max(dt, 1e-6)),
        }
        if "label" in meta:
            lbl = meta["label"]
            sm = lbl == 1
            fm = lbl == 0
            if sm.any():
                rec["labeled_stars_kept"] = f"{int((sm & pred_star).sum())}/{int(sm.sum())} ({100.0 * float((sm & pred_star).sum() / sm.sum()):.1f}%)"
            if fm.any():
                rec["labeled_flaws_passed"] = f"{int((fm & pred_star).sum())}/{int(fm.sum())} ({100.0 * float((fm & pred_star).sum() / fm.sum()):.1f}%)"
        if args.out:
            rec_full = dict(rec)
            rec_full["predictions"] = [
                {"index": i, "logit": round(float(logits[i]), 5), "prob_star": round(float(probs[i]), 5), "is_star": bool(pred_star[i])}
                for i in range(len(logits))
            ]
        else:
            rec_full = rec
        results.append((rec, rec_full))

    summary_payload = {
        "model": str(model_path.name),
        "model_sha256": model_sha256,
        "threshold_logit": args.threshold,
        "threads": max(1, args.threads),
        "files": [r[0] for r in results],
    }
    if args.out:
        full_payload = dict(summary_payload, files=[r[1] for r in results])
        Path(args.out).write_text(json.dumps(full_payload, indent=2) + "\n")
    if args.json:
        print(json.dumps(summary_payload, indent=2))
    else:
        for r, _ in results:
            extra = ""
            if "labeled_stars_kept" in r:
                extra = f" | stars kept: {r['labeled_stars_kept']}, flaws passed: {r['labeled_flaws_passed']}"
            print(f"{Path(r['file']).name}: {r['n_cutouts']} cutouts -> {r['predicted_stars']} stars, {r['predicted_flaws']} flaws ({r['cutouts_per_sec']:,} cutouts/s){extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
