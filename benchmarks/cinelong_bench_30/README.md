# CineLong-Bench (`cinelong_bench_30`)

`cinelong_bench_30` is the primary benchmark reported in the main comparison tables of the CineLong paper (Section 4.2, Table 1, and Appendix Table D.1). It evaluates long-horizon multi-shot audio-visual generation across character re-entry, background return, voice consistency, audio continuity, script adherence, and intra-shot quality.

## Overview & Scale

- **Cases**: 30 cinematic scripts (`classic_v2_001` – `classic_v2_030`), English (`quota_lang = en`).
- **Chunks**: 10 consecutive generation chunks per script = **300 chunks** total.
- **Duration & Timebase**: 345 frames = 14.375 s per chunk at 24 fps, yielding **143.75 s (~2.4 min / 3,450 frames)** per complete chain.
- **Shots & Dialogue**: **928 scripted shots** and **558 speaker-bound dialogue lines** across the 300 chunks.
- **Locations**: All 30 cases carry populated pipe-separated location phrases in `eval_manifest.json` (`30/30` cases).

## Provenance

- The 30 scripts of `cinelong_bench_30` were written by a language model as text re-creations of classic film and TV scenes.
- Characters are described solely through generic `<Subject N>` labels and visual appearance descriptions — **without film titles, character names, or actor names**.
- **No footage, audio, or subtitles** of any original works were used or redistributed; `local_path` in `rollout_chunk_level.csv` and `gt_video` in `eval_manifest.json` are empty across all entries.
- All benchmark source sequences were excluded prior to constructing the CineLong-709K training dataset.

## File Layout & Schema

| File | Description |
|---|---|
| `rollout_chunk_level.csv` | 300 chunk prompt rows (10 columns: `eval_case_id, quota_lang, video_id, local_path, chunk_index, n_chunks, source_start_frame, source_end_frame, n_shots, prompt`). Used directly as input to inference rollouts. |
| `eval_manifest.json` | Parsed structured manifest (`bench_dir`, `n_cases=30`, `cases[]`) containing per-case `locations`, per-chunk `subjects`, `scene_setting`, `overall_soundscape`, `non_diegetic_music`, `shots[]` (with timestamps and speaker-bound `dialogue[]`), `dialogue_lines[]`, and verbatim `h3_prompt`. |
| `targets/scene_return_targets.jsonl` | Fixed Background Recall (BGR) target list (**30 targets** across **10 cases**). |
| `targets/subject_mem_pairs.jsonl` | Fixed Subject Recall (SBR) target list (**52 pairs** across **11 cases**). |
| `MANIFEST.json` | Frozen counts and SHA-256 checksums for all files in this directory. |

## Fixed Cross-Shot Recall Targets (Track 3)

To ensure exact comparability across methods, BGR and SBR are scored on fixed, method-independent target lists selected with a fixed seed:

### Background Recall (BGR) — 30 Targets / 10 Cases
- **Schema**: `{"target_id", "case_id", "a", "b", "location"}` where `a < b` are chunk indices (`0..9`) visiting the same location after at least one intervening chunk (`b - a - 1 >= 1`, chunk gaps `1–4`, offsets `14.375–71.875 s`) set elsewhere.
- **Covered cases (10)**: `classic_v2_001` (5), `classic_v2_002` (3), `classic_v2_003` (5), `classic_v2_004` (3), `classic_v2_005` (1), `classic_v2_006` (3), `classic_v2_007` (3), `classic_v2_008` (3), `classic_v2_009` (1), `classic_v2_010` (3). *(The remaining 20 cases are single-setting or non-returning narratives and do not define BGR return pairs.)*

### Subject Recall (SBR) — 52 Targets / 11 Cases
- **Schema**: `{"target_id", "case_id", "subject", "tier", "a": {"chunk_index", "shot", "subjects"}, "b": {"chunk_index", "shot", "subjects"}, "absent": [...]}` where `absent` lists intervening chunk indices in which `<Subject k>` does not appear (1–4 absent chunks).
- **Tier distribution**: Tier 0 (both single-subject shots): 6; Tier 1 (one single-subject shot): 15; Tier 2 (both multi-subject shots, `<= 3` subjects): 31.
- **Covered cases (11)**: `classic_v2_003` (5), `classic_v2_005` (5), `classic_v2_009` (5), `classic_v2_010` (5), `classic_v2_011` (5), `classic_v2_014` (5), `classic_v2_017` (5), `classic_v2_023` (2), `classic_v2_024` (5), `classic_v2_025` (5), `classic_v2_029` (5).

## License

Released under **CC BY-NC-SA 4.0** (see [`../LICENSE`](../LICENSE)).
