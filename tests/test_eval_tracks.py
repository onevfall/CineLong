"""CPU-only unit tests for CineLong standalone evaluation suite (Tracks 1-4)."""

from __future__ import annotations

import csv
import http.server
import json
import os
import socketserver
import tempfile
import threading
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from eval.common.manifest import Case, Chunk, Shot, load_recall_targets
from eval.common.paths import resolve_model_path
from eval.common.stats import (
    bootstrap_ci,
    holm_bonferroni,
    paired_comparison,
    sign_flip_permutation_test,
)
from eval.common.timeline import ModelTimeline, load_benchmark_cases, verify_video_frame_count
from eval.common.vlm_client import MediaDeliveryError, VLMClient, VLMError
from eval.track1_deterministic import asr_and_spr, run_track1, shot_cut
from eval.track2_smllm_audio import boundary_audio, smllm_judge
from eval.track3_recall import prep_targets, score_recall
from eval.track4_vbench import run_track4
from scripts import aggregate_report

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_case(case_id: str = "case_001", n_chunks: int = 4, quota_lang: str = "en") -> Case:
    chunks = []
    for k in range(n_chunks):
        shots = [
            Shot(index=0, start_sec=0.0, end_sec=5.0, text="The video begins with <Subject 1>.", dialogue=[], subjects=[1]),
            Shot(
                index=1,
                start_sec=5.0,
                end_sec=10.0,
                text="At 00:05.000, the scene cuts to <Subject 1> saying <d>Hello world.</d>",
                dialogue=[{"speaker": 1, "lang": "English", "text": "Hello world."}],
                subjects=[1],
            ),
            Shot(index=2, start_sec=10.0, end_sec=14.375, text="At 00:10.000, the camera cuts to <Subject 2>.", dialogue=[], subjects=[2]),
        ]
        chunks.append(
            Chunk(
                chunk_id=f"{case_id}_c{k:02d}",
                chunk_index=k,
                start_sec=k * 14.375,
                end_sec=(k + 1) * 14.375,
                duration_sec=14.375,
                continuity="first" if k == 0 else "cut",
                subjects={"1": "A tall young woman in a green coat.", "2": "An older man with glasses."},
                scene_setting="A quiet wooden library.",
                dialogue_lines=[{"speaker": 1, "lang": "English", "text": "Hello world."}],
                shots=shots,
                n_shots_annotated=3,
            )
        )
    return Case(case_id=case_id, total_sec=n_chunks * 14.375, n_ids=2, locations=["library"], chunks=chunks, quota_lang=quota_lang)


class TestTimeline(unittest.TestCase):
    """Verify 344-frame vs 345-frame span accounting and loud frame-count verification."""

    def test_contract2_345_and_344_spans_and_seams(self):
        case = _make_dummy_case("classic_v2_001", n_chunks=4)
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "classic_v2_001"
            cdir.mkdir()
            # Full CineLong arm: 4 x 345 = 1380 frames
            rollout_full = {
                "case_id": "classic_v2_001",
                "seed": 20260911,
                "fps": 24,
                "height": 480,
                "width": 832,
                "stitched_frames": 1380,
                "slots": [
                    {
                        "index": i,
                        "start_frame": i * 345,
                        "frames": 345,
                        "output_frames": 345,
                        "state": "ok",
                        "chunk_mp4": f"chunk_{i:02d}.mp4",
                    }
                    for i in range(4)
                ],
            }
            (cdir / "rollout.json").write_text(json.dumps(rollout_full), encoding="utf-8")
            (cdir / "rollout.mp4").write_bytes(b"placeholder")
            tl_full = ModelTimeline.load(td, case)
            self.assertIsNotNone(tl_full)
            self.assertEqual(tl_full.total_frames, 1380)
            self.assertEqual([s.start_frame for s in tl_full.slots], [0, 345, 690, 1035])
            self.assertEqual([s.end_frame for s in tl_full.slots], [345, 690, 1035, 1380])
            self.assertAlmostEqual(tl_full.boundary_time(3), 1035 / 24.0, places=6)
            self.assertEqual(verify_video_frame_count(cdir / "rollout.mp4", tl_full, actual_frames=1380), 1380)

            # Frame-count mismatch MUST fail loudly!
            with self.assertRaises(ValueError):
                verify_video_frame_count(cdir / "rollout.mp4", tl_full, actual_frames=1377)

            # First-frame-chained baseline arm: slot 0 has 345 frames, slots 1..3 have 344 frames (total 1377)
            rollout_344 = {
                "case_id": "classic_v2_001",
                "seed": 20260911,
                "fps": 24,
                "height": 480,
                "width": 832,
                "stitched_frames": 1377,
                "slots": [
                    {
                        "index": i,
                        "start_frame": 0 if i == 0 else 345 + (i - 1) * 344,
                        "frames": 345,
                        "output_frames": 345 if i == 0 else 344,
                        "state": "ok",
                        "chunk_mp4": f"chunk_{i:02d}.mp4",
                    }
                    for i in range(4)
                ],
            }
            (cdir / "rollout.json").write_text(json.dumps(rollout_344), encoding="utf-8")
            tl_344 = ModelTimeline.load(td, case)
            self.assertEqual(tl_344.total_frames, 1377)
            self.assertEqual([s.start_frame for s in tl_344.slots], [0, 345, 689, 1033])
            self.assertAlmostEqual(tl_344.boundary_time(3), 1033 / 24.0, places=6)
            # Verify 2-frame drift fixed at slot 3 (1033 vs nominal 1035)
            self.assertAlmostEqual(tl_full.boundary_time(3) - tl_344.boundary_time(3), 2.0 / 24.0, places=6)
            self.assertEqual(verify_video_frame_count(cdir / "rollout.mp4", tl_344, actual_frames=1377), 1377)

            # Audio seam sample offsets must reflect actual 344-frame slots!
            expected_s1 = int(round(345 / 24.0 * 32000))
            expected_s2 = expected_s1 + int(round(344 / 24.0 * 32000))
            expected_s3 = expected_s2 + int(round(344 / 24.0 * 32000))
            self.assertEqual(tl_344.seam_samples(rate=32000), [(1, expected_s1), (2, expected_s2), (3, expected_s3)])

    def test_legacy_steps_log_fallback_fixes_344_drift(self):
        case = _make_dummy_case("original_v1_001", n_chunks=3)
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "original_v1_001"
            cdir.mkdir()
            # Legacy rollout.json where slots[] falsely claims 345/start_frame=345*i while steps_log has 344
            legacy = {
                "case_id": "original_v1_001",
                "stitched_frames": 345 + 344 + 344,
                "slots": [
                    {"slot": i, "chunk_index": i, "start_frame": i * 345, "frames": 345} for i in range(3)
                ],
                "steps_log": [
                    {"slot": 0, "output_frames": 345},
                    {"slot": 1, "output_frames": 344},
                    {"slot": 2, "output_frames": 344},
                ],
            }
            (cdir / "rollout.json").write_text(json.dumps(legacy), encoding="utf-8")
            (cdir / "rollout.mp4").write_bytes(b"placeholder")
            tl = ModelTimeline.load(td, case)
            self.assertTrue(tl.recomputed_from_output_frames)
            self.assertEqual([s.start_frame for s in tl.slots], [0, 345, 689])
            self.assertEqual(tl.total_frames, 1033)


class TestShotCut(unittest.TestCase):
    """Verify AdaptiveDetector(threshold=3.0, min_scene_len=12) defaults and Hungarian F1."""

    def test_defaults_and_adaptive_detection(self):
        self.assertEqual(shot_cut.DEFAULT_DETECTOR["detector"], "adaptive")
        self.assertEqual(shot_cut.DEFAULT_DETECTOR["threshold"], 3.0)
        self.assertEqual(shot_cut.DEFAULT_DETECTOR["min_scene_len"], 12)

        # Synthetic 120-frame content_val trace at 24 fps with spikes at frame 30, 35 (within min_scene_len=12), and 72
        n = 120
        cv = np.full(n, 4.0, dtype=np.float64)
        cv[30] = 35.0
        cv[35] = 35.0  # suppressed because 35 - 30 < 12
        cv[72] = 40.0
        scores = {"frame": np.arange(n), "time": np.arange(n) / 24.0, "content_val": cv}
        cuts = shot_cut.cuts_from_scores(scores)
        self.assertEqual(len(cuts), 2)
        self.assertAlmostEqual(cuts[0], 30 / 24.0, places=5)
        self.assertAlmostEqual(cuts[1], 72 / 24.0, places=5)

    def test_hungarian_matching_and_f1(self):
        gt = [5.0, 10.0, 15.0]
        det = [5.2, 9.7, 13.0, 15.4]  # 5.2->5.0, 9.7->10.0, 15.4->15.0; 13.0 is FP
        tp, fp, fn, pairs = shot_cut.match_cuts(gt, det, tol=0.5)
        self.assertEqual((tp, fp, fn), (3, 1, 0))
        self.assertEqual(pairs, [(0, 0), (1, 1), (2, 3)])
        p, r, f1 = shot_cut.prf(tp, fp, fn)
        self.assertAlmostEqual(p, 0.75)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(f1, 2 * 0.75 / 1.75)

    def test_case_wide_cut_f1_penalizes_missing_required_chunk_seams(self):
        # 4 chunks with 2 internal cuts each (8 internal) + 3 required "cut" seams = 11 GT cuts.
        case = _make_dummy_case("classic_v2_001", n_chunks=4)
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "classic_v2_001"
            cdir.mkdir()
            rollout_meta = {
                "case_id": "classic_v2_001",
                "seed": 1,
                "fps": 24,
                "height": 480,
                "width": 832,
                "stitched_frames": 4 * 345,
                "slots": [
                    {"index": i, "start_frame": i * 345, "frames": 345, "output_frames": 345, "state": "ok"}
                    for i in range(4)
                ],
            }
            (cdir / "rollout.json").write_text(json.dumps(rollout_meta), encoding="utf-8")
            (cdir / "rollout.mp4").write_bytes(b"placeholder")
            tl = ModelTimeline.load(td, case)
            assert tl is not None

            # Supply ONLY the 8 internal cuts and miss all 3 required chunk seams.
            internal_only = [t for ch in case.chunks for t in tl.gt_cut_times_out(case, ch.chunk_index)]
            self.assertEqual(len(internal_only), 8)
            self.assertEqual(len(tl.gt_cut_times_out(case)), 11)
            _, _, case_row = shot_cut.evaluate_case(case, tl, internal_only)
            self.assertAlmostEqual(case_row["inner_cut_f1@0.5"], 1.0, places=4)
            # Case-wide F1 must be 2*8/(8+11) = 16/19 = 0.8421, NOT 1.0!
            self.assertAlmostEqual(case_row["cut_f1"], round(16.0 / 19.0, 4), places=4)
            self.assertAlmostEqual(case_row["cut_recall@0.5"], round(8.0 / 11.0, 4), places=4)


class TestBoundaryAudio(unittest.TestCase):
    """Verify LJ, SG, Spectral Jump, Transient Ratio, and Cut-off Word detection on synthetic signals."""

    def test_gain_step_silence_gap_and_spectral_jump(self):
        sr = boundary_audio.RATE
        n = int(boundary_audio.CONTEXT_SEC * sr)
        t = np.arange(n, dtype=np.float64) / sr
        mel = boundary_audio.mel_filterbank(sr=sr)

        # Continuous stationary tone across seam -> near-zero LJ, SG, Spectral Jump
        tone = (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        base = boundary_audio.compute_boundary_features(tone, tone, sr=sr, mel=mel)
        self.assertLess(base["loudness_jump_db"], 0.1)
        self.assertEqual(base["gap_sec"], 0.0)
        self.assertLess(base["spectral_jump_db"], 0.2)

        # +12 dB gain step on right side -> LJ ~ 12 dB
        right_loud = (tone * (10.0 ** (12.0 / 20.0))).astype(np.float32)
        loud_feat = boundary_audio.compute_boundary_features(tone, right_loud, sr=sr, mel=mel)
        self.assertAlmostEqual(loud_feat["loudness_jump_db"], 12.0, delta=0.3)

        # 0.3 s silence insertion right after seam -> SG ~ 0.30 s
        n_sil = int(0.30 * sr)
        right_sil = np.concatenate([np.zeros(n_sil, dtype=np.float32), tone[:-n_sil]])
        sil_feat = boundary_audio.compute_boundary_features(tone, right_sil, sr=sr, mel=mel)
        self.assertAlmostEqual(sil_feat["gap_sec"], 0.30, delta=0.04)

        # Frequency shift 440 Hz -> 3500 Hz -> large spectral jump while loudness stays matched
        tone_hi = (0.1 * np.sin(2.0 * np.pi * 3500.0 * t)).astype(np.float32)
        spec_feat = boundary_audio.compute_boundary_features(tone, tone_hi, sr=sr, mel=mel)
        self.assertLess(spec_feat["loudness_jump_db"], 0.5)
        self.assertGreater(spec_feat["spectral_jump_db"], 5.0)

    def test_cutoff_word_measurement(self):
        words = [
            {"start": 13.5, "end": 14.0, "word": "hello", "probability": 0.95},
            {"start": 14.2, "end": 14.37, "word": "tomorr-", "probability": 0.31},
            {"start": 14.5, "end": 14.9, "word": "next", "probability": 0.92},
        ]
        res = boundary_audio.measure_seam_speech(words, seam_sec=14.375)
        self.assertEqual(res["speech_active"], 1)
        self.assertEqual(res["bw_n"], 1)
        self.assertEqual(res["bw_fragment"], 1)
        self.assertEqual(res["bw_low_prob"], 1)
        self.assertEqual(res["cutoff_word"], 1)

        # When word probabilities are unavailable (Transformers fallback), report None instead of 0.
        words_no_prob = [
            {"start": 14.2, "end": 14.37, "word": "tomorrow", "probability": None},
        ]
        res_no_prob = boundary_audio.measure_seam_speech(words_no_prob, seam_sec=14.375, probs_available=False)
        self.assertEqual(res_no_prob["bw_fragment"], 0)
        self.assertIsNone(res_no_prob["bw_low_prob"])
        self.assertIsNone(res_no_prob["cutoff_word"])


class TestVLMClientMockHTTP(unittest.TestCase):
    """Verify VLMClient against a local mock HTTP server."""

    def _start_server(self, handler_cls):
        httpd = socketserver.TCPServer(("127.0.0.1", 0), handler_cls)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        return httpd, f"http://127.0.0.1:{port}/v1"

    def test_fast_fail_401_redacts_secret_and_never_reads_secret_files(self):
        calls = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append(self.headers.get("Authorization"))
                body = b'{"error": "invalid api key: SUPER_SECRET_TOKEN_XYZ"}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        httpd, base_url = self._start_server(Handler)
        env_name = "CINELONG_TEST_VLM_KEY"
        try:
            # Missing env var must raise immediately without touching any disk secret files
            os.environ.pop(env_name, None)
            client_no_key = VLMClient(base_url=base_url, model="mock-vlm", api_key_env=env_name, max_retries=4, sleep_fn=lambda _: None)
            with self.assertRaises(VLMError):
                client_no_key.complete([{"type": "text", "text": "hello"}])
            self.assertEqual(len(calls), 0)

            # HTTP 401 must fail fast (1 attempt, 0 retries) and redact the key from error message
            os.environ[env_name] = "SUPER_SECRET_TOKEN_XYZ"
            client = VLMClient(base_url=base_url, model="mock-vlm", api_key_env=env_name, max_retries=4, sleep_fn=lambda _: None)
            with self.assertRaises(VLMError) as ctx:
                client.complete([{"type": "text", "text": "hello"}])
            self.assertEqual(len(calls), 1)
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertNotIn("SUPER_SECRET_TOKEN_XYZ", str(ctx.exception))
            self.assertIn("<REDACTED>", str(ctx.exception))
        finally:
            os.environ.pop(env_name, None)
            httpd.shutdown()
            httpd.server_close()

    def test_catches_silent_media_drop_and_passes_valid_delivery(self):
        mode = {"prompt_tokens": 20}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                resp = json.dumps(
                    {
                        "model": "mock-vlm",
                        "choices": [{"message": {"content": "black"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": mode["prompt_tokens"], "completion_tokens": 4},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format, *args):
                pass

        httpd, base_url = self._start_server(Handler)
        env_name = "CINELONG_TEST_VLM_KEY"
        os.environ[env_name] = "test-key-123"
        try:
            client = VLMClient(
                base_url=base_url,
                model="mock-vlm",
                api_key_env=env_name,
                min_media_tokens=64,
                max_retries=2,
                sleep_fn=lambda _: None,
            )
            # Silent drop: only 20 prompt_tokens billed for an image probe -> MediaDeliveryError!
            mode["prompt_tokens"] = 20
            with self.assertRaises(MediaDeliveryError):
                client.probe_media_delivery(prefer_video=False)

            # Valid media delivery: 320 prompt_tokens billed -> passes!
            mode["prompt_tokens"] = 320
            res = client.probe_media_delivery(prefer_video=False)
            self.assertTrue(res["ok"])
            self.assertEqual(res["prompt_tokens"], 320)
        finally:
            os.environ.pop(env_name, None)
            httpd.shutdown()
            httpd.server_close()

    def test_retries_on_429_and_503_with_backoff(self):
        state = {"count": 0}
        sleeps = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                state["count"] += 1
                if state["count"] == 1:
                    self.send_response(429)
                    self.end_headers()
                    self.wfile.write(b'{"error": "rate_limited"}')
                elif state["count"] == 2:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"error": "unavailable"}')
                else:
                    body = json.dumps(
                        {
                            "model": "mock-vlm",
                            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 2},
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        httpd, base_url = self._start_server(Handler)
        env_name = "CINELONG_TEST_VLM_KEY"
        os.environ[env_name] = "retry-key"
        try:
            client = VLMClient(
                base_url=base_url,
                model="mock-vlm",
                api_key_env=env_name,
                max_retries=4,
                backoff_base=1.5,
                sleep_fn=sleeps.append,
            )
            res = client.complete([{"type": "text", "text": "ping"}])
            self.assertEqual(res["text"], "ok")
            self.assertEqual(res["attempts"], 3)
            self.assertEqual(sleeps, [1.5, 3.0])
        finally:
            os.environ.pop(env_name, None)
            httpd.shutdown()
            httpd.server_close()


class TestStats(unittest.TestCase):
    """Verify independent deterministic per-test RNG streams, permutation tests, and Holm correction."""

    def test_independent_per_test_rng_streams(self):
        arm = {f"c{i:02d}": 0.70 + 0.01 * i for i in range(12)}
        ref = {f"c{i:02d}": 0.60 + 0.005 * i for i in range(12)}

        r1 = paired_comparison(arm, ref, metric="cut_f1", pair_id="ours_vs_base", seed=20260922, n_resamples=2000)
        # Run another unrelated metric in between; must NOT perturb r1 on rerun!
        _ = paired_comparison(arm, ref, metric="unrelated_metric", pair_id="other", seed=20260922, n_resamples=2000)
        r2 = paired_comparison(arm, ref, metric="cut_f1", pair_id="ours_vs_base", seed=20260922, n_resamples=2000)

        self.assertEqual(r1["ci_lo"], r2["ci_lo"])
        self.assertEqual(r1["ci_hi"], r2["ci_hi"])
        self.assertEqual(r1["p_perm"], r2["p_perm"])
        self.assertEqual(r1["p_method"], "exact")
        self.assertLess(r1["p_perm"], 0.01)

        # Monte Carlo branch for n > 16 is also deterministic
        arm20 = {f"c{i:02d}": 0.8 + 0.002 * i for i in range(20)}
        ref20 = {f"c{i:02d}": 0.7 + 0.001 * i for i in range(20)}
        p_a, m_a = sign_flip_permutation_test(
            [arm20[k] - ref20[k] for k in sorted(arm20)], n_mc=5000, seed=42, metric="spr", pair_id="p1"
        )
        p_b, m_b = sign_flip_permutation_test(
            [arm20[k] - ref20[k] for k in sorted(arm20)], n_mc=5000, seed=42, metric="spr", pair_id="p1"
        )
        self.assertEqual(m_a, "monte_carlo")
        self.assertEqual(p_a, p_b)

    def test_holm_bonferroni(self):
        # Raw p-values: [0.01, 0.04, 0.03, 0.20]
        # Sorted order: 0.01 (x4=0.04), 0.03 (x3=0.09), 0.04 (x2=0.08 -> monotonicity max 0.09), 0.20 (x1=0.20)
        adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
        self.assertAlmostEqual(adj[0], 0.04)
        self.assertAlmostEqual(adj[1], 0.09)
        self.assertAlmostEqual(adj[2], 0.09)
        self.assertAlmostEqual(adj[3], 0.20)


class TestLanguageResolutionAndTrackHelpers(unittest.TestCase):
    """Verify explicit ASR language resolution, frame-exact VBench slicing, and report aggregation."""

    def test_track1_sr_alias(self):
        self.assertEqual(run_track1._resolve_metrics(["sr"]), ["spr"])

    def test_asr_language_resolution_no_silent_zh_fallback(self):
        ch_unlabeled = Chunk(
            chunk_id="c00",
            chunk_index=0,
            start_sec=0.0,
            end_sec=14.375,
            duration_sec=14.375,
            continuity="first",
            subjects={},
            scene_setting="",
            dialogue_lines=[{"speaker": 1, "text": "Good morning."}],
            shots=[],
            n_shots_annotated=1,
        )
        case_en = Case(case_id="c1", total_sec=14.375, n_ids=1, locations=[], chunks=[ch_unlabeled], quota_lang="")
        self.assertEqual(asr_and_spr.resolve_chunk_language(ch_unlabeled, case=case_en, default_lang="en"), "en")

        ch_zh = Chunk(
            chunk_id="c01",
            chunk_index=1,
            start_sec=14.375,
            end_sec=28.75,
            duration_sec=14.375,
            continuity="cut",
            subjects={},
            scene_setting="",
            dialogue_lines=[{"speaker": 1, "lang": "Chinese", "text": "你好"}],
            shots=[],
            n_shots_annotated=1,
        )
        self.assertEqual(asr_and_spr.resolve_chunk_language(ch_zh, case=case_en, default_lang="en"), "zh")

        hits, n_ref = asr_and_spr.recall_tokens("Hello world from CineLong", "hello world cinelong", lang="en")
        self.assertEqual((hits, n_ref), (3, 4))

    def test_vbench_frame_exact_ffmpeg_args(self):
        timing = {"fps": Fraction(24, 1), "offset": Fraction(0, 1), "n_frames": 3450, "fps_float": 24.0}
        cmd, frames = run_track4.frame_exact_ffmpeg_args(
            Path("/tmp/in.mp4"), Path("/tmp/out.mp4"), t0=5.3100, dur=3.6000, timing=timing, ffmpeg="ffmpeg"
        )
        # First frame at/after 5.3100s at 24 fps is frame 128 (pts=5.333333s); delta0 = 0.56 > 0.5 -> s0=1, no dup!
        self.assertEqual(frames[0], 128)
        self.assertEqual(len(frames), len(set(frames)))
        self.assertIn("-frames:v", cmd)
        self.assertEqual(cmd[cmd.index("-frames:v") + 1], str(len(frames)))
        # -ss must be 1 microsecond before frame 128's PTS (5.333332)
        self.assertEqual(cmd[cmd.index("-ss") + 1], "5.333332")

        # Exact integer frame bounds eliminate 1-frame rounding drift on 344-frame continuations:
        # slot 3 starts at frame 1033, ends at frame 1377 (344 frames).
        timing_344 = {"fps": Fraction(24, 1), "offset": Fraction(0, 1), "n_frames": 1377, "fps_float": 24.0}
        cmd_344, frames_344 = run_track4.frame_exact_ffmpeg_args(
            Path("/tmp/in.mp4"),
            Path("/tmp/out.mp4"),
            t0=1033 / 24.0,
            dur=344 / 24.0,
            timing=timing_344,
            ffmpeg="ffmpeg",
            start_frame=1033,
            end_frame=1377,
        )
        self.assertEqual(frames_344[0], 1033)
        self.assertEqual(frames_344[-1], 1376)
        self.assertEqual(len(frames_344), 344)
        self.assertEqual(cmd_344[cmd_344.index("-frames:v") + 1], "344")

        # create_stage_dir creates an isolated temp subdir inside user --scratch-dir so cleanup
        # never deletes unrelated sibling files in --scratch-dir.
        with tempfile.TemporaryDirectory() as user_scratch:
            keeper = Path(user_scratch) / "keep_me.txt"
            keeper.write_text("user data", encoding="utf-8")
            stage = run_track4.create_stage_dir(user_scratch)
            self.assertEqual(stage.parent, Path(user_scratch))
            self.assertNotEqual(stage, Path(user_scratch))
            import shutil

            shutil.rmtree(stage)
            self.assertTrue(keeper.is_file())
            self.assertEqual(keeper.read_text(encoding="utf-8"), "user data")

    def test_smllm_and_recall_validators_and_aggregate(self):
        ok_smllm = smllm_judge.validate_smllm_response(
            {
                "global_script_response_score": 4,
                "score_reason": "Matches main actions.",
                "requirements": [{"id": "r1", "verdict": "satisfied"}],
                "technical_error": None,
            }
        )
        self.assertEqual(ok_smllm["global_script_response_score"], 4)

        # Non-null technical_error MUST fail validation so S-MLLM retries and excludes media failures.
        with self.assertRaises(ValueError):
            smllm_judge.validate_smllm_response(
                {
                    "global_script_response_score": 1,
                    "score_reason": "Video missing.",
                    "requirements": [],
                    "technical_error": "video not received",
                }
            )

        ok_sbr = score_recall.validate_recall_response(
            "sbr",
            {
                "found_a": False,
                "found_b": True,
                "locate_confidence": "low",
                "face_clear": False,
                "face": None,
                "hair": 3,
                "outfit": None,
                "body": 3,
                "overall": 4,
                "reason": "Subject missing in clip A.",
            },
        )
        self.assertEqual(ok_sbr["overall_final"], 1)  # penalized to 1 when not found in both clips

        meta = prep_targets.extract_target_meta({"target_id": "t1", "o70": {"designed": True, "control": True, "bucket": "control"}})
        self.assertTrue(meta["designed"])
        self.assertTrue(meta["control"])
        self.assertEqual(meta["bucket"], "control")

        # End-to-end report aggregation + paired reference test
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "track1").mkdir()
            (root / "track2").mkdir()
            (root / "track3").mkdir()
            with (root / "track1" / "track1_per_case.csv").open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=["case_id", "cut_f1", "spr", "lse_d"])
                wr.writeheader()
                for i in range(6):
                    # Arm has HIGHER lse_d than ref (worse, since lse_d is lower-is-better).
                    wr.writerow({"case_id": f"c{i:02d}", "cut_f1": 0.85 + 0.01 * i, "spr": 0.80 + 0.01 * i, "lse_d": 8.5})
            with (root / "track2" / "track2_per_case.csv").open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=["case_id", "smllm", "smllm_n_scored", "smllm_n_expected"])
                wr.writeheader()
                for i in range(6):
                    wr.writerow({"case_id": f"c{i:02d}", "smllm": 4.1, "smllm_n_scored": 9, "smllm_n_expected": 9})
            with (root / "track3" / "track3_per_case.csv").open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=["case_id", "bgr", "sbr"])
                wr.writeheader()
                for i in range(6):
                    wr.writerow({"case_id": f"c{i:02d}", "bgr": 4.2, "sbr": 4.0})
            ref_csv = root / "ref.csv"
            with ref_csv.open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(
                    fh,
                    fieldnames=["case_id", "cut_f1", "spr", "lse_d", "smllm", "smllm_n_scored", "smllm_n_expected", "bgr", "sbr"],
                )
                wr.writeheader()
                for i in range(6):
                    wr.writerow(
                        {
                            "case_id": f"c{i:02d}",
                            "cut_f1": 0.70,
                            "spr": 0.65,
                            "lse_d": 7.0,
                            "smllm": 3.5,
                            "smllm_n_scored": 8,
                            "smllm_n_expected": 9,
                            "bgr": 3.0,
                            "sbr": 3.1,
                        }
                    )

            report = aggregate_report.build_report(root, reference_csv=ref_csv, n_resamples=500)
            self.assertEqual(report["n_cases"], 6)
            self.assertTrue((root / "summary.csv").is_file())
            self.assertTrue((root / "paired_vs_reference.csv").is_file())
            paired_by_metric = {r["metric"]: r for r in report["paired_vs_reference"]}
            # Registered score columns only: coverage counts (smllm_n_scored, smllm_n_expected) excluded!
            self.assertEqual(set(paired_by_metric.keys()), {"cut_f1", "spr", "lse_d", "smllm", "bgr", "sbr"})
            # Higher lse_d (8.5 vs 7.0) is worse -> 0 wins, direction="down".
            self.assertEqual(paired_by_metric["lse_d"]["direction"], "down")
            self.assertEqual(paired_by_metric["lse_d"]["wins"], 0)

            # Verify Track 3 response cache invalidates when same-path, same-size media bytes change.
            t3_dir = root / "t3_cache_test"
            (t3_dir / "requests").mkdir(parents=True)
            (t3_dir / "media").mkdir(parents=True)
            img_path = t3_dir / "media" / "f0.jpg"
            img_path.write_bytes(b"AAAA1111")
            req = {
                "request_id": "bgr__t0",
                "task": "bgr",
                "target_id": "t0",
                "case_id": "c00",
                "prompt": "judge",
                "parts": [{"type": "media", "kind": "image", "path": "media/f0.jpg"}],
                "meta": {"designed": True, "control": False},
            }
            (t3_dir / "requests" / "bgr.jsonl").write_text(json.dumps(req) + "\n", encoding="utf-8")

            class _FakeVLM:
                model = "mock"
                video_format = "image_url"
                frame_fps = None
                temperature = None
                max_tokens = 256
                calls = 0

                def build_image_part(self, p):
                    return {"type": "image_url", "image_url": {"url": str(p)}}

                def complete(self, content):
                    self.calls += 1
                    return {
                        "text": json.dumps(
                            {"layout": 4, "props": 4, "lighting": 4, "palette": 4, "overall": 4, "reason": "ok"}
                        ),
                        "finish_reason": "stop",
                        "usage": {},
                        "model": self.model,
                        "latency_sec": 0.01,
                    }

            vlm = _FakeVLM()
            score_recall.score_task("bgr", t3_dir, vlm, workers=1)
            self.assertEqual(vlm.calls, 1)
            # Identical bytes -> cached hit (no new VLM call).
            score_recall.score_task("bgr", t3_dir, vlm, workers=1)
            self.assertEqual(vlm.calls, 1)
            # Same path & exact same byte length, different content -> cache invalidated!
            img_path.write_bytes(b"BBBB2222")
            score_recall.score_task("bgr", t3_dir, vlm, workers=1)
            self.assertEqual(vlm.calls, 2)

    def test_paths_env_resolution_and_benchmark_integration(self):
        with tempfile.TemporaryDirectory() as td:
            old_dir = os.environ.get("CINELONG_EVAL_MODELS_DIR")
            old_clip = os.environ.get("CINELONG_MODEL_CLIP")
            try:
                os.environ["CINELONG_EVAL_MODELS_DIR"] = td
                os.environ.pop("CINELONG_MODEL_CLIP", None)
                resolved = Path(resolve_model_path("clip"))
                self.assertTrue(str(resolved).startswith(td))
                override = str(Path(td) / "custom_clip")
                os.environ["CINELONG_MODEL_CLIP"] = override
                self.assertEqual(str(resolve_model_path("clip")), override)
            finally:
                if old_dir is None:
                    os.environ.pop("CINELONG_EVAL_MODELS_DIR", None)
                else:
                    os.environ["CINELONG_EVAL_MODELS_DIR"] = old_dir
                if old_clip is None:
                    os.environ.pop("CINELONG_MODEL_CLIP", None)
                else:
                    os.environ["CINELONG_MODEL_CLIP"] = old_clip

        # Verify unified loader against bench30 and longer15 manifests & targets
        b30_cases = load_benchmark_cases("bench30")
        self.assertEqual(len(b30_cases), 30)
        self.assertEqual(sum(len(c.chunks) for c in b30_cases), 300)
        self.assertEqual(len(load_recall_targets("bgr", "bench30")), 30)
        self.assertEqual(len(load_recall_targets("sbr", "bench30")), 52)

        l15_cases = load_benchmark_cases("longer15")
        self.assertEqual(len(l15_cases), 15)
        self.assertEqual(sum(len(c.chunks) for c in l15_cases), 350)
        l15_bgr = load_recall_targets("bgr", "longer15")
        l15_sbr = load_recall_targets("sbr", "longer15")
        self.assertEqual(len(l15_bgr), 35)
        self.assertEqual(len(l15_sbr), 95)
        bgr_buckets = {prep_targets.extract_target_meta(t)["bucket"] for t in l15_bgr}
        sbr_buckets = {prep_targets.extract_target_meta(t)["bucket"] for t in l15_sbr}
        self.assertEqual(bgr_buckets, {"within_horizon", "beyond_horizon"})
        self.assertEqual(sbr_buckets, {"control", "within_horizon", "beyond_horizon"})
        self.assertEqual(sum(1 for t in l15_sbr if prep_targets.extract_target_meta(t)["control"]), 15)


class TestRepositoryHygiene(unittest.TestCase):
    """Verify zero forbidden internal strings, secret files, or GPL/AGPL code in owned paths."""

    def test_zero_forbidden_strings_across_eval_and_scripts(self):
        # Construct forbidden patterns dynamically so literal internal identifiers never appear in this file.
        word_boundary_forbidden = [
            "kl" + "ing",
            "ming" + "hongc",
        ]
        forbidden = [
            "/" + "m2v" + "_intern",
            "/" + "ytech" + "_",
            "/" + "lustre" + "/",
            "/" + "root" + "/",
            "wan" + "qing",
            "WQ_" + "API_KEY",
            "10." + "83.",
            "kuai" + "shou",
            "gif" + "show",
            "caiming" + "hong",
            "yangzhen" + "hao",
            "onev" + "fall/iclr2027_cinelong",
            "onev" + "fall/diffsynth-studio-core-copy",
            "振" + "豪",
            "claude-code/" + "0.1.0",
            "GNU GENERAL PUBLIC " + "LICENSE",
            "GNU AFFERO GENERAL PUBLIC " + "LICENSE",
            "ep-ad8xsj" + "-",
            "ep-gzygyu" + "-",
        ]
        import re

        wb_patterns = [(tok, re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE)) for tok in word_boundary_forbidden]
        scan_roots = [
            REPO_ROOT / "cinelong",
            REPO_ROOT / "eval",
            REPO_ROOT / "scripts",
            REPO_ROOT / "benchmarks",
            REPO_ROOT / "README.md",
            REPO_ROOT / "LICENSE",
            REPO_ROOT / "requirements-infer.txt",
            REPO_ROOT / "requirements-eval.txt",
        ]
        hits = []
        for target in scan_roots:
            files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
            for path in files:
                if path.suffix in {".pyc", ".png", ".jpg", ".mp4", ".wav"}:
                    continue
                if path.suffix == ".secret":
                    hits.append(f"secret file found: {path}")
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                lower = text.lower()
                for token in forbidden:
                    if token.lower() in lower:
                        hits.append(f"{path.relative_to(REPO_ROOT)}: matched forbidden token {token!r}")
                for token, pat in wb_patterns:
                    if pat.search(text):
                        hits.append(f"{path.relative_to(REPO_ROOT)}: matched forbidden word {token!r}")
        self.assertEqual(hits, [], "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
