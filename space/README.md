---
title: Glass-Plate Blink Comparator
emoji: 🔭
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-4.0
models:
  - 13fragments/plate-flaw-applause-tabular
  - 13fragments/plate-flaw-classifier
short_description: Blink historical sky plates and compare star filters
---

# Glass-Plate Blink Comparator

Interactive static comparator for real multi-epoch historical glass plates from APPLAUSE DR4 (Bamberg Southern Sky Patrol 1963–1969, Hamburg Grosser Schmidt 1960–1974, and Hamburg AG 1957).

- **Curated Blink Demo:** Eight curated cases (known variable stars plus one suspected single-plate artifact) aligned on a North-up sky grid. Click what changed before revealing classifier predictions.
- **Failure Gallery:** Inspect two documented misses side by side, including the variable star `V1111 Cep` (`0/4` kept by `plate_flaw_applause_tabular_v1`) and a compact suspected artifact on `GS05117` scored positive on a single plate.
- **Catalog Overlay:** Toggle SExtractor detections on any epoch to compare `APPLAUSE DR4` (`>= 0.90`) against frozen `plate_flaw_applause_tabular_v1` (`recall-safe`, `481 KiB` ONNX, zero pixels).

All cutouts come strictly from authorized development archives (`102`, `106`, and Bamberg `dev_expanded`), leaving single-use sealed confirmation sets (`301` Tartu, `401` Tautenburg, and Bamberg Confirmation A/B/C) untouched. Scans are APPLAUSE DR4 (CC0 1.0); variable-star metadata is from AAVSO VSX via VizieR.
