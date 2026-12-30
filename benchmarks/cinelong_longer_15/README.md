# CineLong Longer-Horizon Benchmark (`cinelong_longer_15`)

`cinelong_longer_15` is the supplementary long-horizon benchmark reported in Appendix D.5 of the CineLong paper. It tests long-range audio-visual memory well beyond the 143.75 s chains of `cinelong_bench_30` and beyond the longest training video in CineLong-709K (148 s).

## Overview & Scale

- **Cases**: 15 original English scripts (`quota_lang = en`) evenly balanced across **5 domains** (3 scripts per domain):
  - **30-chunk chains (5 cases — 431.25 s / ~7.2 min / 10,350 frames each; 1 per domain)**:
    - `original_v1_001` (`drama`)
    - `original_v1_002` (`nature_doc`)
    - `original_v1_003` (`interview_podcast`)
    - `original_v1_005` (`sports_fitness`)
    - `original_v1_006` (`travel_vlog`)
  - **20-chunk chains (10 cases — 287.50 s / ~4.8 min / 6,900 frames each; 2 per domain)**:
    - `original_v1_008`, `original_v1_009` (`drama`)
    - `original_v1_010`, `original_v1_011` (`nature_doc`)
    - `original_v1_012`, `original_v1_013` (`interview_podcast`)
    - `original_v1_016`, `original_v1_017` (`sports_fitness`)
    - `original_v1_018`, `original_v1_019` (`travel_vlog`)
- **Total Chunks**: `5 × 30 + 10 × 20` = **350 chunks** (345 frames = 14.375 s per chunk at 24 fps).
- **Shots & Dialogue**: **1,120 scripted shots** and **657 speaker-bound dialogue lines**.
- **Generic Entities**: Every character is referenced exclusively through `<Subject N>` tags without personal names, film titles, or actor references.

## Designed Revisit Targets & Horizon Buckets

Every script carries a frozen per-case return registry (`cases/<case_id>/registry.json`). Primary metrics use only `designed=true` returns (plus `control=true` short-gap sanity returns for SBR); undesigned returns are recorded in `registry.json` for completeness and excluded from primary scoring. Animals and non-human entities are never memory targets (`kind == "human"` and `sbr_registered == true` required for SBR).

Chunk gap is `gap = b - a - 1`, corresponding to keyframe offset interval `[gap, gap + 1] × 14.375 s` relative to the start of returning chunk `b`.

| Task | Total | Designed (Primary) | Control (Gap 1, 14.4–28.8 s) | `within_horizon` (Gaps 5, 8; 71.9–129.4 s) | `beyond_horizon` (Gaps 11–24; 158.1–359.4 s) |
|---|---:|---:|---:|---:|---:|
| **BGR** (`scene_return_targets.jsonl`) | **35** | 35 | 0 | 15 (gap 5: 10, gap 8: 5) | 20 (gap 11: 10, gap 13: 5, gap 20: 5) |
| **SBR** (`subject_mem_pairs.jsonl`) | **95** | 80 | 15 (1 / case) | 25 (gap 5: 15, gap 8: 10) | 55 (gap 11: 15, gap 13: 10, gap 16: 15, gap 20: 10, gap 24: 5) |
| **Combined Designed** | **115** | **115** | — | **40** | **75** (exceeds 148 s max training horizon) |

- Every domain has exactly **7 BGR targets** and **19 SBR pairs** (16 designed + 3 control).
- SBR tier breakdown across the 95 pairs: Tier 0 (both single-subject): **80**; Tier 1 (one single-subject): **11**; Tier 2 (both multi-subject, `<= 3` subjects): **4**.

## Originality & Quality Verification

All 15 scripts were authored from scratch and passed multi-stage quality and originality checks prior to freezing:

1. **Automated structural validation (`cases/<case_id>/validation.json`)**: All 15 cases pass with `ok = true`, **0 errors**, and **0 warnings** (verified shot timing, prompt formatting, speaker attribution, character/location presence parity, and character-length budgets).
2. **Multi-round independent review**: Each script underwent planning review, multi-aspect revision, strict multi-model review gates, and dedicated long-gap revisit audits.
3. **Dialogue web-originality check**: Across the full parent original-script authoring corpus (1,774 dialogue lines), automated web search found **0 matches** to existing famous quotes, slogans, lyrics, or advertisements while detecting **30/30** seeded positive-control famous quotes.
4. **IP screening**: Automated IP screening over the full authoring corpus produced **0 flags** (1 manual review item confirmed false positive). No source video, audio, or copyrighted scripts are included.

## File Layout & Deterministic Target Derivation

| File | Description |
|---|---|
| `rollout_chunk_level.csv` | 350 chunk prompt rows preserving the exact 10-column schema of `cinelong_bench_30/rollout_chunk_level.csv` (`local_path` empty on all rows). |
| `eval_manifest.json` | Structured 15-case manifest with populated `locations` and `n_transitions` matching `cases/*/script_meta.json`. |
| `cases/<case_id>/script_meta.json` | Case premise, domain, visual style, subject definitions, canonical location sentences, and per-chunk scene structure. |
| `cases/<case_id>/registry.json` | Complete character, location, and voice return registry (`designed`, `control`, `return_shots`, `keyframe_offset_sec`). |
| `cases/<case_id>/validation.json` | Frozen per-case validation record (`ok=true`, `n_errors=0`, `n_warnings=0`). |
| `select_targets.py` | Standalone stdlib-only script that deterministically reproduces `targets/scene_return_targets.jsonl` (35 BGR) and `targets/subject_mem_pairs.jsonl` (95 SBR) from `cases/*` and `eval_manifest.json`. |
| `targets/scene_return_targets.jsonl` | 35 derived BGR targets (`target_id, case_id, a, b, location, meta`). |
| `targets/subject_mem_pairs.jsonl` | 95 derived SBR pairs (`target_id, case_id, subject, tier, a, b, absent, meta`). |
| `MANIFEST.json` | Frozen counts and SHA-256 checksums for all files in this directory. |

To re-derive the target files from scratch and verify exact determinism:

```bash
python3 -B benchmarks/cinelong_longer_15/select_targets.py \
  --cases-dir benchmarks/cinelong_longer_15/cases \
  --manifest benchmarks/cinelong_longer_15/eval_manifest.json \
  --out /tmp/cinelong_longer_15_targets
```

## License

Released under **CC BY-NC-SA 4.0** (see [`../LICENSE`](../LICENSE)).
