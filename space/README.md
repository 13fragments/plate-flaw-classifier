---
title: Glass-Plate Blink Comparator
emoji: 🔭
colorFrom: gray
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-4.0
models:
  - 13fragments/plate-flaw-applause-tabular
  - 13fragments/plate-flaw-classifier
short_description: Blink real 1957–1974 sky plates and inspect star-vs-flaw calls
---

# Glass-Plate Blink Comparator

Interactive static comparator for real multi-epoch historical glass plates from APPLAUSE DR4 (Bamberg Southern Sky Patrol 1963–1969, Hamburg Grosser Schmidt 1960–1974, and Hamburg AG 1957).

- **Blink Challenge:** Eight real variable stars, eruptive binaries, and a dust-flaw trick case aligned on a North-up sky grid. Click what changed before revealing the model scores.
- **Failure Gallery:** Inspect honest misses side by side, including the blended binary `V1111 Cep` (`0/4` kept by `plate_flaw_applause_tabular_v1`) and a circular emulsion pinhole on `GS05117` that fooled single-plate morphology.
- **Catalog Overlay:** Toggle SExtractor detections on any epoch to compare `APPLAUSE DR4` (`>= 0.90`) against frozen `plate_flaw_applause_tabular_v1` (`recall-safe`, `481 KB` ONNX, zero pixels).

All cutouts come strictly from authorized development archives (`102`, `106`, and Bamberg `dev_expanded`), leaving single-use sealed confirmation sets (`301` Tartu, `401` Tautenburg, and Bamberg Confirmation A/B/C) untouched. Scans are APPLAUSE DR4 (CC0 1.0); variable-star metadata is from AAVSO VSX via VizieR.
