#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface-hub>=0.26",
# ]
# ///
"""Publish plate_flaw_bamberg_v1 artifacts to Hugging Face Hub and verify live CLI execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "13fragments/plate-flaw-classifier"
COLLECTION_NAMESPACE = "13fragments"
COLLECTION_TITLE = "Bamberg Astronomical Plate Classifiers"
COLLECTION_DESCRIPTION = (
    "Compact CPU-first classifiers for separating real stars from emulsion flaws "
    "on digitized APPLAUSE Bamberg glass plates."
)
COLLECTION_NOTE = (
    "338 KB fused ONNX point-source classifier (2,753 cutouts/s/core, "
    "-41% to -86% flaws on sealed Bamberg)."
)

RELEASE_FILES = [
    "plate_flaw_bamberg_v1.onnx",
    "classify_plates.py",
    "config.json",
    "CITATION.cff",
    "LICENSE",
    "NOTICE",
    "PROVENANCE.md",
    "SHA256SUMS",
    "models/third/network_0.pt",
    "models/third/network_1.pt",
    "models/third/network_2.pt",
    "examples/bamberg_sample.npz",
    "eval/RESULTS.md",
    "eval/pareto_metrics.csv",
    "eval/pareto_flaws_vs_size.png",
    "eval/pareto_flaws_vs_size.svg",
    "eval/pareto_flaws_vs_latency.png",
    "eval/pareto_flaws_vs_latency.svg",
]


def verify_checksums(stage_dir: Path) -> None:
    """Validate SHA256SUMS inside the staged upload directory."""
    sums_path = stage_dir / "SHA256SUMS"
    for line in sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel_path = line.split("  ", 1)
        target = stage_dir / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Missing file listed in SHA256SUMS: {rel_path}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {rel_path}: {actual} != {expected}")


def stage_release(stage_dir: Path) -> None:
    """Copy exact Hugging Face release artifacts into stage_dir."""
    shutil.copy2(REPO_ROOT / "eval" / "HF_MODEL_CARD.md", stage_dir / "README.md")
    for rel in RELEASE_FILES:
        src = REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing release artifact: {src}")
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    verify_checksums(stage_dir)


def ensure_collection(api: HfApi, repo_id: str) -> str:
    """Create or locate the annotated collection and register the model."""
    assert len(COLLECTION_DESCRIPTION) <= 150, len(COLLECTION_DESCRIPTION)
    existing = list(api.list_collections(owner=COLLECTION_NAMESPACE))
    col = next((c for c in existing if c.title == COLLECTION_TITLE), None)
    if col is None:
        col = api.create_collection(
            title=COLLECTION_TITLE,
            namespace=COLLECTION_NAMESPACE,
            description=COLLECTION_DESCRIPTION,
            exists_ok=True,
        )
    api.add_collection_item(
        collection_slug=col.slug,
        item_id=repo_id,
        item_type="model",
        note=COLLECTION_NOTE,
        exists_ok=True,
    )
    return col.slug


def verify_live_cli(repo_id: str) -> dict:
    """Execute the hosted PEP 723 CLI from an empty directory against the live HF URL."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/classify_plates.py"
    with tempfile.TemporaryDirectory(prefix="pfc_hf_verify_") as tmp:
        proc = subprocess.run(
            ["uv", "run", url, "--example", "--json"],
            cwd=tmp,
            check=True,
            capture_output=True,
            text=True,
        )
    payload = json.loads(proc.stdout)
    res = payload["files"][0]
    assert res["n_cutouts"] == 200, res
    assert res["predicted_stars"] == 104 and res["predicted_flaws"] == 96, res
    assert res["labeled_stars_kept"] == "97/100 (97.0%)", res
    assert res["labeled_flaws_passed"] == "7/100 (7.0%)", res
    expected_sha = hashlib.sha256((REPO_ROOT / "plate_flaw_bamberg_v1.onnx").read_bytes()).hexdigest()
    assert payload["model_sha256"] == expected_sha, (payload["model_sha256"], expected_sha)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish plate_flaw_bamberg_v1 to Hugging Face Hub.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help=f"Target HF repo (default: {DEFAULT_REPO_ID})")
    parser.add_argument("--private", action="store_true", help="Create repo as private instead of public.")
    parser.add_argument("--dry-run", action="store_true", help="Stage and verify checksums without uploading.")
    parser.add_argument("--skip-collection", action="store_true", help="Skip creating/updating the HF collection.")
    parser.add_argument("--skip-e2e", action="store_true", help="Skip live-URL uv run verification.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="pfc_hf_stage_") as tmp:
        stage_dir = Path(tmp)
        stage_release(stage_dir)
        staged = sorted(str(p.relative_to(stage_dir)) for p in stage_dir.rglob("*") if p.is_file())
        print(f"Staged and checksum-verified {len(staged)} files.")
        if args.dry_run:
            for item in staged:
                print(f"  {item}")
            return 0

        api = HfApi()
        who = api.whoami()
        print(f"Authenticated to Hugging Face as: {who.get('name')}")
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=args.private)
        commit = api.upload_folder(
            repo_id=args.repo_id,
            folder_path=str(stage_dir),
            repo_type="model",
            commit_message="Publish plate_flaw_bamberg_v1 (sealed Phase 3 Bamberg release)",
        )
        print(f"Uploaded to https://huggingface.co/{args.repo_id} ({commit.commit_url})")

    if not args.skip_collection and not args.private:
        slug = ensure_collection(api, args.repo_id)
        print(f"Collection updated: https://huggingface.co/collections/{slug}")

    if not args.skip_e2e and not args.private:
        payload = verify_live_cli(args.repo_id)
        print("Live-URL CLI verification passed:", json.dumps(payload["files"][0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
