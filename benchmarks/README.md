# CineLong Benchmarks

This directory contains the two frozen, text-only evaluation benchmarks used in the CineLong paper. Both suites share the same structured chunk-level prompt format (345 frames = 14.375 s per chunk at 24 fps, multi-shot descriptions with cut timestamps, `<Subject N>` entity tags, and speaker-bound `<d>[Lang] ...</d>` dialogue) and can be evaluated with the same four-track evaluation harness in `eval/`.

## Suite Comparison

| Property | `cinelong_bench_30` (Main Table) | `cinelong_longer_15` (Appendix D.5) |
|---|---|---|
| **Paper reference** | Section 4.2 & Table 1 / Table D.1 | Appendix D.5 (Supplementary Long-Horizon Benchmark) |
| **Scripts (cases)** | 30 (`classic_v2_001` – `classic_v2_030`) | 15 (`original_v1_001` – `original_v1_019`, 5 domains) |
| **Chain length** | 10 chunks (143.75 s / ~2.4 min) | 10 × 20 chunks (287.5 s / ~4.8 min) + 5 × 30 chunks (431.25 s / ~7.2 min) |
| **Total chunks** | 300 | 350 |
| **Total scripted shots** | 928 | 1,120 |
| **Total dialogue lines** | 558 | 657 |
| **Domains** | Diverse classic film & TV scene re-creations | 5 domains: `drama`, `nature_doc`, `interview_podcast`, `sports_fitness`, `travel_vlog` (3 cases each) |
| **BGR targets (`scene_return_targets.jsonl`)** | 30 fixed targets (10 cases) | 35 designed targets across all 15 cases (15 `within_horizon` + 20 `beyond_horizon`) |
| **SBR targets (`subject_mem_pairs.jsonl`)** | 52 fixed pairs (11 cases) | 95 pairs across all 15 cases (80 designed: 25 `within_horizon` + 55 `beyond_horizon`; + 15 gap-1 `control`) |
| **Beyond-horizon (>148 s) revisits** | — (within 144 s chain) | 75 designed revisits (55 SBR + 20 BGR, absences 158.1–359.4 s) |
| **Per-case registries** | Manifest only (`eval_manifest.json`) | Full `cases/<case_id>/{script_meta,registry,validation}.json` + standalone `select_targets.py` |
| **License** | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 |

## Directory Structure

```text
benchmarks/
├── LICENSE                       # CC BY-NC-SA 4.0 terms & scope notice
├── README.md                     # This file
├── validate_benchmarks.py        # Schema, integrity, SHA-256, and hygiene validator CLI
├── cinelong_bench_30/
│   ├── README.md
│   ├── MANIFEST.json
│   ├── rollout_chunk_level.csv
│   ├── eval_manifest.json
│   └── targets/
│       ├── scene_return_targets.jsonl
│       └── subject_mem_pairs.jsonl
└── cinelong_longer_15/
    ├── README.md
    ├── MANIFEST.json
    ├── rollout_chunk_level.csv
    ├── eval_manifest.json
    ├── select_targets.py
    ├── cases/<case_id>/{script_meta.json, registry.json, validation.json}
    └── targets/
        ├── scene_return_targets.jsonl
        └── subject_mem_pairs.jsonl
```

## Validation & Reproducibility

Verify schema compliance, row/target counts, referential integrity against `eval_manifest.json`, SHA-256 checksums in `MANIFEST.json`, and release hygiene for both benchmarks:

```bash
python3 -B benchmarks/validate_benchmarks.py
```

Re-derive the exact `cinelong_longer_15` BGR (35) and SBR (95) target sets deterministically from the per-case registries:

```bash
python3 -B benchmarks/cinelong_longer_15/select_targets.py --out /tmp/longer15_targets
```

## Ethics & License

Both benchmark suites contain text scripts, structured metadata, and evaluation target lists only — no video files, audio recordings, subtitles, portraits, face features, or voice samples are included. All characters are identified strictly by generic `<Subject N>` tags without film titles, character names, or actor names. Both suites are released under [CC BY-NC-SA 4.0](LICENSE).
