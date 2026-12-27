#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Create, populate, and publish the Zenodo Model record for plate_flaw_bamberg_v1.

Uses Zenodo's InvenioRDM REST API (/api/records) with ZENODO_TOKEN_13F.

Workflow:
  1. run-with-credentials -- uv run spike/publish_zenodo.py reserve
  2. Backfill reserved DOI into CITATION.cff, README.md, eval/HF_MODEL_CARD.md, SHA256SUMS,
     tag GitHub v1.0.0, and update Hugging Face to obtain the final HF commit SHA.
  3. run-with-credentials -- uv run spike/publish_zenodo.py publish --draft-id <ID> --hf-commit <SHA>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
API_BASE = "https://zenodo.org/api"
VERSION = "v1.0.0"
PUB_DATE = "2026-12-22"
ZIP_NAME = f"plate-flaw-classifier-{VERSION}.zip"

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


def api_request(
    method: str,
    path: str,
    token: str,
    body: bytes | dict | list | None = None,
    content_type: str = "application/json",
) -> dict:
    url = path if path.startswith("http") else f"{API_BASE}{path}"
    data = None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.inveniordm.v1+json",
    }
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode("utf-8")
        else:
            data = body
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo {method} {url} -> HTTP {exc.code}: {err_body}") from exc


def build_description(hf_commit: str) -> str:
    short_sha = hf_commit[:8]
    return (
        "<p><strong>plate_flaw_bamberg_v1</strong> ranks detections on Bamberg Southern Sky Patrol "
        "plates (APPLAUSE DR4 archives 203, 204, and 205). The 330 KiB ONNX network uses a cutout, "
        "a local star profile, and nine catalog measurements. One CPU core processed 2,753 cutouts/s.</p>\n"
        "<h3>Held-out results</h3>\n"
        "<p>The combined primary test failed. On 100 Bamberg plates in eleven fields the network kept "
        "93.31% of labeled stars and passed 7.12% of proxy flaws at the 0.3446 cutoff. The single-cutout "
        "network kept 91.05% and passed 12.06%. Proxy flaws can include one-time outbursts.</p>\n"
        "<p>For predicted trails shorter than 1.5 pixels, the network kept 37 of 40 asteroid detections "
        "against 38 for the single-cutout network. The one-sided 95% lower bound was −10.26 percentage "
        "points, below the required −3. The supplementary result below five pixels was 158 of 171. "
        "Transfer to Hamburg 110 and 111 failed with 38.74% star retention at the locked cutoff.</p>\n"
        "<h3>Files</h3>\n"
        f"<p><code>{ZIP_NAME}</code> packages the Hugging Face release at commit "
        f"<code>{short_sha}</code>: fused 3-seed ONNX model (<code>plate_flaw_bamberg_v1.onnx</code>), "
        "PyTorch seed weights (<code>models/third/network_{0,1,2}.pt</code>), standalone "
        "zero-install CPU CLI (<code>classify_plates.py</code>), real 200-cutout worked sample "
        "from sealed Confirmation A (<code>examples/bamberg_sample.npz</code>), sealed evaluation "
        "tables and Pareto plots (<code>eval/</code>), <code>config.json</code>, "
        "<code>CITATION.cff</code>, <code>LICENSE</code>, <code>NOTICE</code>, "
        "<code>PROVENANCE.md</code>, <code>README.md</code>, and <code>SHA256SUMS</code> "
        "(checksums for every archived artifact).</p>\n"
        "<h3>Links</h3>\n"
        "<ul>\n"
        "<li>Model on Hugging Face: <a href=\"https://huggingface.co/13fragments/plate-flaw-classifier\">"
        "huggingface.co/13fragments/plate-flaw-classifier</a></li>\n"
        "<li>Training code and full experiment log: "
        "<a href=\"https://github.com/13fragments/plate-flaw-classifier\">"
        "github.com/13fragments/plate-flaw-classifier</a></li>\n"
        "</ul>\n"
        "<h3>License and credit</h3>\n"
        "<p>Model weights and worked sample: CC BY-NC 4.0 (preserving compatibility with ESA "
        "Gaia DR3 CC BY-NC 3.0 IGO). Inference and training scripts: MIT License. "
        "<code>NOTICE</code> contains full Gaia DR3 (ESA/DPAC), APPLAUSE DR4 (DFG/AIP/Bamberg/Hamburg/Tartu), "
        "and SkyBoT (IMCCE) attributions.</p>\n"
        "<h3>Known limits</h3>\n"
        "<p>Transient completeness and moving-object recovery remain unknown. Use only with "
        "Bamberg Southern Sky Patrol cutouts and their local plate context.</p>"
    )


def build_payload(hf_commit: str) -> dict:
    return {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "model"},
            "title": "plate-flaw-classifier (plate_flaw_bamberg_v1)",
            "publication_date": PUB_DATE,
            "publisher": "Zenodo",
            "version": VERSION,
            "creators": [
                {
                    "person_or_org": {
                        "type": "organizational",
                        "name": "13fragments",
                    }
                },
                {
                    "person_or_org": {
                        "type": "personal",
                        "given_name": "Christian",
                        "family_name": "Gruber",
                        "identifiers": [
                            {"identifier": "0009-0004-8520-1529", "scheme": "orcid"}
                        ],
                    },
                    "affiliations": [{"name": "13fragments"}],
                },
            ],
            "description": build_description(hf_commit),
            "rights": [
                {"id": "cc-by-nc-4.0"},
                {"id": "mit"},
            ],
            "languages": [{"id": "eng"}],
            "subjects": [
                {"subject": "astronomy"},
                {"subject": "astronomical plates"},
                {"subject": "APPLAUSE"},
                {"subject": "Bamberg Southern Sky Patrol"},
                {"subject": "transient detection"},
                {"subject": "plate flaw classification"},
                {"subject": "ONNX"},
                {"subject": "computer vision"},
            ],
            "related_identifiers": [
                {
                    "identifier": f"https://huggingface.co/13fragments/plate-flaw-classifier/tree/{hf_commit}",
                    "scheme": "url",
                    "relation_type": {"id": "issupplementto"},
                    "resource_type": {"id": "model"},
                },
                {
                    "identifier": f"https://github.com/13fragments/plate-flaw-classifier/tree/{VERSION}",
                    "scheme": "url",
                    "relation_type": {"id": "issupplementto"},
                    "resource_type": {"id": "software"},
                },
                {
                    "identifier": "https://www.plate-archive.org/",
                    "scheme": "url",
                    "relation_type": {"id": "isderivedfrom"},
                    "resource_type": {"id": "dataset"},
                },
                {
                    "identifier": "https://gea.esac.esa.int/archive/",
                    "scheme": "url",
                    "relation_type": {"id": "isderivedfrom"},
                    "resource_type": {"id": "dataset"},
                },
            ],
        },
    }


def build_release_zip(zip_path: Path) -> tuple[int, str]:
    """Create deterministic ZIP of the exact HF release files and verify SHA256SUMS."""
    sums_lines = (REPO_ROOT / "SHA256SUMS").read_text().splitlines()
    for line in sums_lines:
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {rel}: {actual} != {expected}")

    with tempfile.TemporaryDirectory(prefix="pfc_zenodo_stage_") as tmp:
        stage = Path(tmp)
        shutil.copy2(REPO_ROOT / "eval" / "HF_MODEL_CARD.md", stage / "README.md")
        for rel in RELEASE_FILES:
            src = REPO_ROOT / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing release file: {src}")
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        files = sorted(p for p in stage.rglob("*") if p.is_file())
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for f in files:
                rel = f.relative_to(stage).as_posix()
                info = zipfile.ZipInfo(rel, date_time=(2026, 12, 22, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, f.read_bytes())

    raw = zip_path.read_bytes()
    return len(raw), hashlib.md5(raw).hexdigest()


def cmd_reserve(token: str, hf_commit: str) -> int:
    draft = api_request("POST", "/records", token, build_payload(hf_commit))
    draft_id = draft["id"]
    reserved = api_request("POST", f"/records/{draft_id}/draft/pids/doi", token)
    doi = reserved.get("pids", {}).get("doi", {}).get("identifier")
    parent_id = reserved.get("parent", {}).get("id")
    print(json.dumps({
        "draft_id": draft_id,
        "reserved_doi": doi,
        "parent_id": parent_id,
        "draft_url": f"https://zenodo.org/uploads/{draft_id}",
    }, indent=2))
    return 0


def cmd_publish(token: str, draft_id: str, hf_commit: str, dry_run: bool) -> int:
    # 1. Update draft metadata with final HF commit SHA
    payload = build_payload(hf_commit)
    draft = api_request("GET", f"/records/{draft_id}/draft", token)
    # Preserve reserved DOI in pids!
    if draft.get("pids"):
        payload["pids"] = draft["pids"]
    api_request("PUT", f"/records/{draft_id}/draft", token, payload)

    # 2. Build zip and upload via InvenioRDM 3-step file API
    with tempfile.TemporaryDirectory(prefix="pfc_zenodo_zip_") as tmp:
        zip_path = Path(tmp) / ZIP_NAME
        size_bytes, md5_hex = build_release_zip(zip_path)
        print(f"Built {ZIP_NAME}: {size_bytes:,} bytes, md5={md5_hex}")
        if dry_run:
            return 0

        # Delete any existing draft file with same key if retrying
        existing = api_request("GET", f"/records/{draft_id}/draft/files", token)
        for entry in existing.get("entries", []):
            api_request("DELETE", f"/records/{draft_id}/draft/files/{entry['key']}", token)

        api_request("POST", f"/records/{draft_id}/draft/files", token, [{"key": ZIP_NAME}])
        api_request(
            "PUT",
            f"/records/{draft_id}/draft/files/{ZIP_NAME}/content",
            token,
            zip_path.read_bytes(),
            content_type="application/octet-stream",
        )
        committed = api_request("POST", f"/records/{draft_id}/draft/files/{ZIP_NAME}/commit", token)
        assert committed.get("checksum") == f"md5:{md5_hex}", committed
        print("File uploaded and MD5 verified on Zenodo:", committed.get("checksum"))

    # 3. Publish!
    pub = api_request("POST", f"/records/{draft_id}/draft/actions/publish", token)
    print(json.dumps({
        "id": pub.get("id"),
        "status": pub.get("status"),
        "doi": pub.get("pids", {}).get("doi", {}).get("identifier"),
        "concept_doi": pub.get("parent", {}).get("pids", {}).get("doi", {}).get("identifier"),
        "record_url": f"https://zenodo.org/records/{pub.get('id')}",
    }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Reserve DOI and publish plate_flaw_bamberg_v1 on Zenodo.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_res = sub.add_parser("reserve", help="Create Zenodo draft and reserve DOI.")
    p_res.add_argument("--hf-commit", required=True, help="Current HF commit SHA.")

    p_pub = sub.add_parser("publish", help="Update metadata, upload zip, and publish Zenodo draft.")
    p_pub.add_argument("--draft-id", required=True, help="Zenodo draft record ID.")
    p_pub.add_argument("--hf-commit", required=True, help="Final HF commit SHA.")
    p_pub.add_argument("--dry-run", action="store_true", help="Update metadata and build zip without uploading/publishing.")

    args = parser.parse_args()
    token = os.environ["ZENODO_TOKEN_13F"]
    if args.cmd == "reserve":
        return cmd_reserve(token, args.hf_commit)
    return cmd_publish(token, args.draft_id, args.hf_commit, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
