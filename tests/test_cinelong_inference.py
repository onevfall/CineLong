#!/usr/bin/env python
"""CPU unit tests for the CineLong pure-inference package."""

from __future__ import annotations

import io
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import urllib.error

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cinelong import chunk0_cache, export_lora, gdma_router, keyframe_candidates, rollout, shot_detect  # noqa: E402
from diffsynth.utils.lora.minimax_h3 import MiniMaxH3LoRALoader  # noqa: E402

SHOT_FRAMES = {0: (4, 30), 1: (60, 88)}


def _candidates_for(chunk_id: int, directory: pathlib.Path | None = None):
    refs = []
    for shot, frames in SHOT_FRAMES.items():
        for frame in frames:
            if directory is not None:
                path = directory / f"c{chunk_id:02d}_s{shot}_f{frame}.jpg"
                if not path.exists():
                    path.write_bytes(f"chunk-{chunk_id}-shot-{shot}-frame-{frame}".encode())
                digest = gdma_router.sha256_of(path)
                path_str = str(path)
            else:
                path_str = f"/tmp/cinelong_test_c{chunk_id:02d}_s{shot}_f{frame}.jpg"
                digest = f"{chunk_id:02d}{shot}{frame}".ljust(64, "0")
            refs.append(
                gdma_router.CandidateRef(
                    shot=shot,
                    frame=frame,
                    sec_in_chunk=frame / 24.0,
                    path=path_str,
                    sha256=digest,
                )
            )
    return tuple(refs)


def _make_request(
    history_ids=(0, 1, 2, 3, 4, 5, 6),
    target_id=7,
    capacity=2,
    prompt="the detective returns to the cafe",
    directory: pathlib.Path | None = None,
):
    cards = tuple(
        gdma_router.HistoryChunkCard(
            chunk_id=i,
            start_sec=14.375 * i,
            end_sec=14.375 * (i + 1),
            caption=f"chunk {i} caption",
            detected_shot_count=len(SHOT_FRAMES),
            candidates=_candidates_for(i, directory=directory),
        )
        for i in history_ids
    )
    return gdma_router.HistoryRoutingRequest(
        target=gdma_router.TargetBrief(
            chunk_id=target_id,
            prompt=prompt,
            start_sec=14.375 * target_id,
            frames=345,
        ),
        history=cards,
        max_memory_chunks=capacity,
        story_context=tuple(
            gdma_router.StoryBeat(
                chunk_id=c.chunk_id,
                start_sec=c.start_sec,
                end_sec=c.end_sec,
                caption=c.caption,
            )
            for c in cards
        ),
    )


def _assessment_json(chunk_id: int, *, useful: bool = True, relevance: float = 0.5, keyframes=None):
    picks = (
        [{"shot": shot, "frame": frames[0]} for shot, frames in SHOT_FRAMES.items()]
        if keyframes is None
        else keyframes
    )
    return json.dumps(
        {
            "schema_version": gdma_router.SCHEMA_VERSION,
            "chunk_id": chunk_id,
            "useful": useful,
            "relevance_score": relevance,
            "keyframe_per_shot": picks,
        }
    )


def _fake_evidence_for(request: gdma_router.HistoryRoutingRequest):
    out = {}
    for card in request.history:
        imgs = tuple(
            {
                "shot": ref.shot,
                "frame": ref.frame,
                "sec_in_chunk": ref.sec_in_chunk,
                "path": ref.path,
                "sha256": ref.sha256,
                "bytes": 64,
            }
            for ref in card.candidates
        )
        out[card.chunk_id] = gdma_router.ImageEvidence(chunk_id=card.chunk_id, images=imgs)
    return out


class FakeBackend:
    name = "fake_openai"

    def __init__(self, handler, *, model="fake-vlm", temperature=None):
        self.handler = handler
        self.model = model
        self.temperature = temperature
        self.calls = []
        self._lock = threading.Lock()

    def describe(self):
        return {
            "backend": self.name,
            "model": self.model,
            "base_url": "https://example.invalid/v1",
            "temperature": self.temperature,
            "max_images": 12,
        }

    def config_identity(self):
        return self.describe()

    def answer(self, prompt, images, *, drop_temperature: bool = False):
        chunk_id = int(prompt.split("history chunk ")[1].split("\n")[0])
        with self._lock:
            self.calls.append((chunk_id, drop_temperature))
        result = self.handler(chunk_id, prompt, list(images), drop_temperature)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, gdma_router.BackendAnswer):
            return result
        return gdma_router.BackendAnswer(
            text=result,
            model=self.model,
            finish_reason="stop",
            usage={"prompt_tokens": 100, "completion_tokens": 50},
            latency_sec=0.01,
        )


class GDMARouterTests(unittest.TestCase):
    def _write_fake_images(self, directory: pathlib.Path):
        images = []
        for ref in _candidates_for(0, directory=directory):
            images.append(
                {
                    "shot": ref.shot,
                    "frame": ref.frame,
                    "sec_in_chunk": ref.sec_in_chunk,
                    "path": ref.path,
                    "sha256": ref.sha256,
                    "bytes": pathlib.Path(ref.path).stat().st_size,
                }
            )
        return images

    def test_default_omits_temperature_and_explicit_zero_sends_zero(self):
        sent_payloads = []

        def fake_post(url, payload, *, headers, timeout):
            sent_payloads.append(payload)
            return {
                "model": "gemini-3.1-pro-preview",
                "choices": [{"message": {"content": _assessment_json(0)}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 42},
            }

        orig_post = gdma_router._post_json
        gdma_router._post_json = fake_post
        prev_key = os.environ.get("TEST_CINELONG_API_KEY")
        os.environ["TEST_CINELONG_API_KEY"] = "unit-test-token"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                imgs = self._write_fake_images(pathlib.Path(tmp))
                b_default = gdma_router.OpenAICompatibleRoutingBackend(
                    api_key_env="TEST_CINELONG_API_KEY"
                )
                b_default.answer("hello", imgs)
                b_zero = gdma_router.OpenAICompatibleRoutingBackend(
                    api_key_env="TEST_CINELONG_API_KEY",
                    temperature=0.0,
                )
                b_zero.answer("hello", imgs)
        finally:
            gdma_router._post_json = orig_post
            if prev_key is None:
                os.environ.pop("TEST_CINELONG_API_KEY", None)
            else:
                os.environ["TEST_CINELONG_API_KEY"] = prev_key

        self.assertEqual(len(sent_payloads), 2)
        self.assertNotIn("temperature", sent_payloads[0])
        self.assertIn("temperature", sent_payloads[1])
        self.assertEqual(sent_payloads[1]["temperature"], 0.0)

    def test_http_401_fails_fast_without_burning_retries(self):
        attempts = {"count": 0}

        def fake_urlopen(req, timeout=None):
            attempts["count"] += 1
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                hdrs={},
                fp=io.BytesIO(b'{"error": "invalid_api_key"}'),
            )

        orig_urlopen = gdma_router.urllib.request.urlopen
        gdma_router.urllib.request.urlopen = fake_urlopen
        prev_key = os.environ.get("TEST_CINELONG_API_KEY")
        os.environ["TEST_CINELONG_API_KEY"] = "bad-token"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                req = _make_request(history_ids=(0,), target_id=1, capacity=2, directory=pathlib.Path(tmp))
                ev = {0: gdma_router.image_evidence(0, req.history[0].candidates)}
                backend = gdma_router.OpenAICompatibleRoutingBackend(
                    api_key_env="TEST_CINELONG_API_KEY"
                )
                agent = gdma_router.GDMARoutingAgent(backend, max_retries=6, retry_wait_sec=0.0)
                with self.assertRaises(gdma_router.RouterFatalError) as ctx:
                    agent.route(req, ev)
        finally:
            gdma_router.urllib.request.urlopen = orig_urlopen
            if prev_key is None:
                os.environ.pop("TEST_CINELONG_API_KEY", None)
            else:
                os.environ["TEST_CINELONG_API_KEY"] = prev_key

        self.assertEqual(attempts["count"], 1)
        self.assertIn("HTTP 401", str(ctx.exception))

    def test_timeout_drop_temperature_and_empty_retry_flags(self):
        seen_drops = []
        call_no = {"n": 0}

        def handler(chunk_id, prompt, images, drop_temp):
            seen_drops.append(drop_temp)
            call_no["n"] += 1
            if call_no["n"] == 1:
                raise gdma_router.RouterCallError("timed out", is_timeout=True)
            if call_no["n"] == 2:
                return gdma_router.BackendAnswer(text="", model="fake-vlm", finish_reason="length")
            return _assessment_json(chunk_id, relevance=0.8)

        req = _make_request(history_ids=(0,), target_id=1, capacity=2)
        backend = FakeBackend(handler, temperature=0.0)
        agent = gdma_router.GDMARoutingAgent(
            backend,
            max_retries=4,
            retry_wait_sec=0.0,
            empty_retry=2,
            timeout_drop_temperature=True,
        )
        route, meta, _ = agent.route(req, _fake_evidence_for(req))
        self.assertEqual(route.selected_chunk_ids, (0,))
        self.assertEqual(seen_drops, [False, True, True])
        self.assertEqual(meta["router_empty_retry"], 2)
        self.assertTrue(meta["router_timeout_drop_temperature"])
        self.assertEqual(meta["temperature_dropped_chunks"], [0])
        self.assertEqual(meta["empty_retried_chunks"], [0])

    def test_eight_way_parallel_preserves_deterministic_ordering_and_tiebreak(self):
        req = _make_request(history_ids=tuple(range(8)), target_id=8, capacity=2)
        scores = {0: 0.5, 1: 0.9, 2: 0.5, 3: 0.9, 4: 0.9, 5: 0.2, 6: 0.1, 7: 0.8}
        useful = {i: True for i in range(8)}
        useful[1] = False  # High relevance but marked not useful -> must not be selected.

        def handler(chunk_id, prompt, images, drop_temp):
            # Finish higher chunk IDs earlier to verify deterministic ordering.
            time.sleep((8 - chunk_id) * 0.005)
            return _assessment_json(chunk_id, useful=useful[chunk_id], relevance=scores[chunk_id])

        agent = gdma_router.GDMARoutingAgent(
            FakeBackend(handler),
            parallel=8,
            retry_wait_sec=0.0,
        )
        route, meta, calls = agent.route(req, _fake_evidence_for(req))
        # Chunks 3 and 4 tie at 0.9 and are useful (chunk 1 has useful=False); chunk 3 & 4 win.
        self.assertEqual(route.selected_chunk_ids, (3, 4))
        self.assertEqual([c["chunk_id"] for c in calls], list(range(8)))
        self.assertEqual([e["chunk_id"] for e in meta["per_chunk"]], list(range(8)))

        # Pure tie-break check: all equal relevance -> earliest chunks (0, 1) win.
        tie_agent = gdma_router.GDMARoutingAgent(
            FakeBackend(lambda cid, *_: _assessment_json(cid, useful=True, relevance=0.5)),
            parallel=8,
            retry_wait_sec=0.0,
        )
        tie_route, _, _ = tie_agent.route(req, _fake_evidence_for(req))
        self.assertEqual(tie_route.selected_chunk_ids, (0, 1))

    def test_stale_route_rejected_on_sha_prompt_k_or_backend_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir()
            step_dir = root / "routing" / "step_03"
            req = _make_request(history_ids=(0, 1, 2), target_id=3, capacity=2, directory=img_dir)
            ev = {c.chunk_id: gdma_router.image_evidence(c.chunk_id, c.candidates) for c in req.history}
            backend = FakeBackend(lambda cid, *_: _assessment_json(cid, relevance=0.1 * (cid + 1)))
            agent = gdma_router.GDMARoutingAgent(backend, parallel=3, retry_wait_sec=0.0)
            route, _, _ = agent.route(req, ev, persist_dir=step_dir)

            # Exact match succeeds.
            reloaded = gdma_router.load_persisted_route(
                step_dir, req, backend_config=agent.config_identity()
            )
            self.assertIsNotNone(reloaded)
            self.assertEqual(reloaded.selected_chunk_ids, route.selected_chunk_ids)

            # 1. Candidate SHA-256 changed -> rejected.
            mutated_cards = list(req.history)
            c0 = mutated_cards[0]
            bad_cand = gdma_router.CandidateRef(
                shot=c0.candidates[0].shot,
                frame=c0.candidates[0].frame,
                sec_in_chunk=c0.candidates[0].sec_in_chunk,
                path=c0.candidates[0].path,
                sha256="f" * 64,
            )
            mutated_cards[0] = gdma_router.HistoryChunkCard(
                chunk_id=c0.chunk_id,
                start_sec=c0.start_sec,
                end_sec=c0.end_sec,
                caption=c0.caption,
                detected_shot_count=c0.detected_shot_count,
                candidates=(bad_cand,) + c0.candidates[1:],
            )
            req_sha_changed = gdma_router.HistoryRoutingRequest(
                target=req.target,
                history=tuple(mutated_cards),
                max_memory_chunks=req.max_memory_chunks,
                story_context=req.story_context,
            )
            with self.assertRaises(gdma_router.RouteRejected):
                gdma_router.load_persisted_route(
                    step_dir, req_sha_changed, backend_config=agent.config_identity()
                )

            # 2. Target prompt changed -> rejected.
            req_prompt_changed = _make_request(
                history_ids=(0, 1, 2),
                target_id=3,
                capacity=2,
                prompt="a totally different scene",
                directory=img_dir,
            )
            with self.assertRaises(gdma_router.RouteRejected):
                gdma_router.load_persisted_route(
                    step_dir, req_prompt_changed, backend_config=agent.config_identity()
                )

            # 3. K (max_memory_chunks) changed -> rejected.
            req_k_changed = _make_request(
                history_ids=(0, 1, 2),
                target_id=3,
                capacity=1,
                directory=img_dir,
            )
            with self.assertRaises(gdma_router.RouteRejected):
                gdma_router.load_persisted_route(
                    step_dir, req_k_changed, backend_config=agent.config_identity()
                )

            # 4. Backend model / temperature changed -> rejected.
            diff_cfg = dict(agent.config_identity())
            diff_cfg["temperature"] = 0.7
            with self.assertRaises(gdma_router.RouteRejected):
                gdma_router.load_persisted_route(step_dir, req, backend_config=diff_cfg)

    def test_partial_per_call_progress_persists_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            step_dir = pathlib.Path(tmp) / "routing" / "step_04"
            req = _make_request(history_ids=(0, 1, 2, 3), target_id=4, capacity=2)
            ev = _fake_evidence_for(req)

            def fail_chunk_2(chunk_id, prompt, images, drop_temp):
                if chunk_id == 2:
                    raise gdma_router.RouterFatalError("HTTP 401 simulated failure on chunk 2")
                return _assessment_json(chunk_id, relevance=0.2 * (chunk_id + 1))

            b1 = FakeBackend(fail_chunk_2)
            agent1 = gdma_router.GDMARoutingAgent(b1, parallel=1, retry_wait_sec=0.0)
            with self.assertRaises(gdma_router.RouterFatalError):
                agent1.route(req, ev, persist_dir=step_dir)

            # Chunks 0 and 1 were already persisted immediately before chunk 2 failed!
            self.assertTrue((step_dir / "chunk_00.json").is_file())
            self.assertTrue((step_dir / "chunk_01.json").is_file())
            self.assertFalse((step_dir / "chunk_02.json").is_file())
            self.assertFalse((step_dir / "route.json").is_file())

            # On resume, only chunks 2 and 3 should hit the backend; 0 and 1 reuse disk cache.
            b2 = FakeBackend(lambda cid, *_: _assessment_json(cid, relevance=0.2 * (cid + 1)))
            agent2 = gdma_router.GDMARoutingAgent(b2, parallel=2, retry_wait_sec=0.0)
            route, meta, _ = agent2.route(req, ev, persist_dir=step_dir)
            self.assertEqual(sorted(cid for cid, _ in b2.calls), [2, 3])
            self.assertEqual(route.selected_chunk_ids, (2, 3))
            self.assertTrue((step_dir / "route.json").is_file())
            self.assertTrue(meta["per_chunk"][0]["reused_chunk_cache"])
            self.assertTrue(meta["per_chunk"][1]["reused_chunk_cache"])
            self.assertFalse(meta["per_chunk"][2]["reused_chunk_cache"])

    def test_local_vlm_identity_preserves_response_model_and_fingerprint(self):
        orig_get = gdma_router._get_json
        health_state = {"fp": "fp_model_v1", "path": "/models/qwen_v1"}

        def fake_get(url, *, headers, timeout):
            return {"status": "ok", "fingerprint": health_state["fp"], "model_path": health_state["path"]}

        gdma_router._get_json = fake_get
        try:
            backend = gdma_router.make_backend("local_vlm", local_router_url="http://127.0.0.1:8711")
            self.assertNotEqual(backend.model, gdma_router.DEFAULT_ROUTER_MODEL)
            backend.probe_health()
            cfg1 = backend.config_identity()
            self.assertEqual(cfg1["server_fingerprint"], "fp_model_v1")
            self.assertEqual(cfg1["model"], "local_vlm:fp_model_v1")

            req = _make_request(history_ids=(0,), target_id=1, capacity=2)
            ev = _fake_evidence_for(req)
            orig_answer = backend.answer
            backend.answer = lambda prompt, imgs, drop_temperature=False: gdma_router.BackendAnswer(
                text=_assessment_json(0, relevance=0.9),
                model="local_vlm:fp_model_v1",
                finish_reason="stop",
            )
            try:
                agent = gdma_router.GDMARoutingAgent(backend, parallel=1, retry_wait_sec=0.0)
                _, meta, calls = agent.route(req, ev)
            finally:
                backend.answer = orig_answer
            self.assertEqual(calls[0]["meta"]["model"], "local_vlm:fp_model_v1")
            self.assertEqual(meta["model"], "local_vlm:fp_model_v1")

            # Switching the server checkpoint changes config_identity SHA-256.
            health_state["fp"] = "fp_model_v2"
            backend2 = gdma_router.make_backend("local_vlm", local_router_url="http://127.0.0.1:8711")
            backend2.probe_health()
            self.assertNotEqual(
                gdma_router.canonical_json_sha256(cfg1),
                gdma_router.canonical_json_sha256(backend2.config_identity()),
            )
        finally:
            gdma_router._get_json = orig_get


class Chunk0CacheTests(unittest.TestCase):
    @staticmethod
    def _noise_frames(count=5, height=48, width=64, seed=7):
        rng = np.random.default_rng(seed)
        return [
            Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
            for _ in range(count)
        ]

    def test_key_is_cwd_independent_and_sensitive_to_file_size(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            model_a = pathlib.Path(tmp1) / "model_a.safetensors"
            model_a.write_bytes(b"0" * 128)
            proc_dir = pathlib.Path(tmp1) / "processor"
            proc_dir.mkdir()
            (proc_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            orig_cwd = os.getcwd()
            try:
                os.chdir(tmp1)
                k1 = chunk0_cache.build_key(
                    base_model_paths=[str(model_a)],
                    processor_path=str(proc_dir),
                    prompt="test prompt",
                    frames=5,
                    canvas=(48, 64),
                    steps=50,
                    seed=20260911,
                    video_shift=12.0,
                    audio_shift=3.0,
                    fps=24,
                )
                k_rel1 = chunk0_cache.build_key(
                    base_model_paths=["nonexistent_rel/a.safetensors"],
                    processor_path="nonexistent_rel/proc",
                    prompt="test prompt",
                    frames=5,
                    canvas=(48, 64),
                    steps=50,
                    seed=20260911,
                    video_shift=12.0,
                    audio_shift=3.0,
                    fps=24,
                )
                os.chdir(tmp2)
                k2 = chunk0_cache.build_key(
                    base_model_paths=[str(model_a)],
                    processor_path=str(proc_dir),
                    prompt="test prompt",
                    frames=5,
                    canvas=(48, 64),
                    steps=50,
                    seed=20260911,
                    video_shift=12.0,
                    audio_shift=3.0,
                    fps=24,
                )
                k_rel2 = chunk0_cache.build_key(
                    base_model_paths=["nonexistent_rel/a.safetensors"],
                    processor_path="nonexistent_rel/proc",
                    prompt="test prompt",
                    frames=5,
                    canvas=(48, 64),
                    steps=50,
                    seed=20260911,
                    video_shift=12.0,
                    audio_shift=3.0,
                    fps=24,
                )
            finally:
                os.chdir(orig_cwd)

            self.assertEqual(chunk0_cache.key_digest(k1), chunk0_cache.key_digest(k2))
            self.assertEqual(k1, k2)
            self.assertEqual(chunk0_cache.key_digest(k_rel1), chunk0_cache.key_digest(k_rel2))

            # Changing model file size changes the key digest.
            model_a.write_bytes(b"0" * 256)
            k3 = chunk0_cache.build_key(
                base_model_paths=[str(model_a)],
                processor_path=str(proc_dir),
                prompt="test prompt",
                frames=5,
                canvas=(48, 64),
                steps=50,
                seed=20260911,
                video_shift=12.0,
                audio_shift=3.0,
                fps=24,
            )
            self.assertNotEqual(chunk0_cache.key_digest(k1), chunk0_cache.key_digest(k3))

            # Bare string must raise TypeError (prevents JSON-string char-by-char bug).
            with self.assertRaises(TypeError):
                chunk0_cache.build_key(
                    base_model_paths='["/a.safetensors"]',
                    processor_path=str(proc_dir),
                    prompt="p",
                    frames=5,
                    canvas=(48, 64),
                    steps=50,
                    seed=1,
                    video_shift=12.0,
                    audio_shift=3.0,
                    fps=24,
                )

    def test_atomic_roundtrip_and_legacy_fallback(self):
        video = self._noise_frames()
        audio = torch.randn(2, 1024)
        latent = torch.randn(2, 32, 8, dtype=torch.float32)
        key = chunk0_cache.build_key(
            base_model_paths=["/does/not/exist/a.safetensors"],
            processor_path="/does/not/exist/proc",
            prompt="hello world",
            frames=5,
            canvas=(48, 64),
            steps=50,
            seed=20260911,
            video_shift=12.0,
            audio_shift=3.0,
            fps=24,
        )
        with tempfile.TemporaryDirectory() as root:
            cache = chunk0_cache.Chunk0Cache(root)
            entry = cache.store("case_01", 0, key, video=video, audio=audio, audio_latent=latent)
            self.assertIsNotNone(entry)
            # Duplicate store is a clean no-op leaving zero temp dirs.
            cache.store("case_01", 0, key, video=video, audio=audio, audio_latent=latent)
            siblings = [p.name for p in entry.parent.iterdir()]
            self.assertEqual(siblings, [entry.name])

            got = cache.load("case_01", 0, key, device="cpu", dtype=torch.float32)
            self.assertIsNotNone(got)
            restored, got_audio, got_latent = got
            self.assertEqual(len(restored), len(video))
            for before, after in zip(video, restored):
                self.assertTrue(np.array_equal(np.asarray(before), np.asarray(after)))
            self.assertTrue(torch.equal(audio, got_audio))
            self.assertTrue(torch.equal(latent, got_latent))

            # Legacy fallback reader matches generation params regardless of path fields.
            legacy_got = cache.load_legacy(
                root,
                "case_01",
                0,
                prompt="hello world",
                frames=5,
                canvas=(48, 64),
                steps=50,
                seed=20260911,
                video_shift=12.0,
                audio_shift=3.0,
                fps=24,
                device="cpu",
                dtype=torch.float32,
            )
            self.assertIsNotNone(legacy_got)
            legacy_miss = cache.load_legacy(
                root,
                "case_01",
                0,
                prompt="different prompt",
                frames=5,
                canvas=(48, 64),
                steps=50,
                seed=20260911,
                video_shift=12.0,
                audio_shift=3.0,
                fps=24,
                device="cpu",
                dtype=torch.float32,
            )
            # Legacy fallback reader rejects cfg_scale mismatch and mismatched v2 model identity.
            legacy_cfg_miss = cache.load_legacy(
                root,
                "case_01",
                0,
                prompt="hello world",
                frames=5,
                canvas=(48, 64),
                steps=50,
                seed=20260911,
                video_shift=12.0,
                audio_shift=3.0,
                fps=24,
                cfg_scale=4.0,
                device="cpu",
                dtype=torch.float32,
            )
            self.assertIsNone(legacy_cfg_miss)

            legacy_model_miss = cache.load_legacy(
                root,
                "case_01",
                0,
                prompt="hello world",
                frames=5,
                canvas=(48, 64),
                steps=50,
                seed=20260911,
                video_shift=12.0,
                audio_shift=3.0,
                fps=24,
                cfg_scale=1.0,
                base_model_paths=["/other/different_shard.safetensors"],
                device="cpu",
                dtype=torch.float32,
            )
            self.assertIsNone(legacy_model_miss)

            # Cached text embedding digest participates in v2 cache key.
            key_te = chunk0_cache.build_key(
                base_model_paths=["/does/not/exist/a.safetensors"],
                processor_path="/does/not/exist/proc",
                prompt="hello world",
                frames=5,
                canvas=(48, 64),
                steps=50,
                seed=20260911,
                video_shift=12.0,
                audio_shift=3.0,
                fps=24,
                text_embed_sha256="a" * 64,
            )
            self.assertNotEqual(chunk0_cache.key_digest(key), chunk0_cache.key_digest(key_te))
            self.assertIsNone(legacy_miss)


class ShotDetectAndCandidatesTests(unittest.TestCase):
    def test_shot_detect_finds_synthetic_cuts_and_respects_min_scene_len(self):
        # 3 visually distinct shots (differing in hue, saturation, and brightness) of 20 frames each.
        dark_navy = Image.new("RGB", (64, 48), (15, 25, 65))
        bright_amber = Image.new("RGB", (64, 48), (245, 220, 70))
        pale_mint = Image.new("RGB", (64, 48), (210, 245, 235))
        frames = [dark_navy] * 20 + [bright_amber] * 20 + [pale_mint] * 20
        spans = shot_detect.detect_shot_spans(frames, threshold=27.0, min_scene_len=12)
        self.assertEqual([(s.start, s.end) for s in spans], [(0, 20), (20, 40), (40, 60)])

        # A cut within min_scene_len of either end must be rejected, and a 4-frame
        # burst cannot open a 4-frame shot (second boundary 4 frames later is rejected).
        tail_burst = [dark_navy] * 25 + [bright_amber] * 5
        self.assertEqual(
            [(s.start, s.end) for s in shot_detect.detect_shot_spans(tail_burst, threshold=27.0, min_scene_len=12)],
            [(0, 30)],
        )
        mid_burst = [dark_navy] * 20 + [bright_amber] * 4 + [dark_navy] * 20
        spans_burst = shot_detect.detect_shot_spans(mid_burst, threshold=27.0, min_scene_len=12)
        self.assertEqual([(s.start, s.end) for s in spans_burst], [(0, 20), (20, 44)])
        self.assertTrue(all(s.frames >= 12 for s in spans_burst))

    def test_keyframe_candidates_dedup_quality_and_budget(self):
        self.assertEqual(keyframe_candidates.shot_budget(12, 24), 1)
        self.assertEqual(keyframe_candidates.shot_budget(36, 24), 2)
        self.assertEqual(keyframe_candidates.shot_budget(240, 24), 4)
        self.assertEqual(keyframe_candidates.chunk_budget(3, 345, 24), 6)  # 3 + floor(14.375/4)=6
        self.assertEqual(keyframe_candidates.chunk_budget(10, 345, 24), 12)  # capped at 12

        class LabelledImg:
            def __init__(self, label):
                self.label = label
                self.img = Image.new("RGB", (16, 16), (label * 17 % 256, 40, 80))

            def convert(self, mode):
                return self.img.convert(mode)

        class FakeClip:
            def features(self, images):
                rows = []
                for im in images:
                    vec = np.zeros(16, dtype="float32")
                    vec[im.label % 16] = 1.0
                    rows.append(vec)
                return np.stack(rows)

            def describe(self):
                return {"clip_model_path": "fake-clip", "clip_config_sha256": "0" * 16}

        class FakeHPS:
            def score(self, image_paths, prompt):
                scores = {0: 9.0, 24: 5.0, 48: 8.5, 72: 8.0, 96: 7.8}
                mu = [scores.get(int(pathlib.Path(p).stem.split("_f")[1]), 7.0) for p in image_paths]
                return mu, [0.2] * len(mu), "fake-hpsv3"

        # 2 shots of 48 frames (2s each): shot 0 has labels 1->2 (24 dropped by margin 1.5),
        # shot 1 has labels 3->4->5 (all within margin).
        labels = [1] * 24 + [2] * 24 + [3] * 24 + [4] * 24 + [5] * 24
        frames = [LabelledImg(lb) for lb in labels]
        shots = [shot_detect.ShotSpan(0, 48), shot_detect.ShotSpan(48, 120)]
        with tempfile.TemporaryDirectory() as tmp:
            cands = keyframe_candidates.build_chunk_candidates(
                frames,
                shots,
                chunk_id=0,
                caption="two shots",
                directory=tmp,
                fps=24,
                embedder=FakeClip(),
                scorer=FakeHPS(),
                max_per_chunk=3,
            )
            # Shot 0 keeps offset 0 (offset 24 dropped by hpsv3_below_shot_margin).
            self.assertEqual(cands.offsets_for_shot(0), (0,))
            # Chunk budget = min(3, 2 + floor(5/4)=3) -> shot 1 keeps its top 2 (48, 72), drops 96.
            self.assertEqual(cands.offsets_for_shot(1), (48, 72))
            reasons = {f.offset: f.drop_reason for f in cands.dropped}
            self.assertEqual(reasons[24], "hpsv3_below_shot_margin")
            self.assertEqual(reasons[96], "chunk_budget")


class RolloutMemoryMathTests(unittest.TestCase):
    def test_predecessor_audio_split_and_boundary_tail_math(self):
        # Simulate slot 0 (345 frames, 575 audio latents) -> slot 1 (345 frames).
        slot0 = rollout.Slot(
            index=0,
            chunk_index=0,
            start_frame=0,
            frames=345,
            caption="chunk 0",
            state="gen",
            video=[Image.new("RGB", (16, 16))] * 345,
            audio=torch.zeros(2, 460000),
            audio_latent=torch.arange(2 * 32 * 575, dtype=torch.float32).reshape(2, 32, 575),
            tail_latent=torch.zeros(1, 24, 7, 30, 52),
            keyframes=[(torch.zeros(1, 24, 1, 30, 52), 10)],
        )
        slot1 = rollout.Slot(index=1, chunk_index=1, start_frame=345, frames=345, caption="chunk 1")

        class DummyArgs:
            memory_selection = "recent"
            max_memory_chunks = 2
            memory_selection_seed = 42
            tail_clips = 1

        ctx, rec = rollout.assemble_memory_context(
            [slot0, slot1],
            slot1,
            args=DummyArgs(),
            case_id="case_01",
            route=None,
            encode_chosen=lambda s, offs: [],
        )
        # Boundary tail: 22 pixel frames -> rel_start = -22, audio_head = 538, tail_audio = 37.
        self.assertEqual(ctx.tail[1], -22)
        self.assertEqual(ctx.tail_audio[0].shape[-1], 37)
        self.assertEqual(ctx.past[0].audio_latent.shape[-1], 538)
        # Re-concatenating prefix + suffix recovers the exact undivided audio latent.
        rejoined = torch.cat([ctx.past[0].audio_latent, ctx.tail_audio[0]], dim=-1)
        self.assertTrue(torch.equal(rejoined, slot0.audio_latent))
        self.assertTrue(rec["past"][0]["audio_split_for_tail"])
        self.assertAlmostEqual(ctx.tail_audio[1], -345 * (5.0 / 3.0) + 538, places=5)

        # Explicit non-agent pick_mode must not be overwritten by router keyframes.
        fake_route = gdma_router.HistoryRoute(
            target_chunk_id=1,
            selected_chunk_ids=(0,),
            keyframes={0: ((0, 99),)},
        )
        encoded_calls = []
        ctx_mid, rec_mid = rollout.assemble_memory_context(
            [slot0, slot1],
            slot1,
            args=DummyArgs(),
            case_id="case_01",
            route=fake_route,
            encode_chosen=lambda s, offs: encoded_calls.append(offs) or [(torch.zeros(1, 24, 1, 30, 52), o) for o in offs],
            pick_mode="shot_mid",
        )
        self.assertEqual(encoded_calls, [])
        self.assertEqual(rec_mid["past"][0]["keyframe_source"], "pick")
        self.assertEqual(rec_mid["past"][0]["keyframe_offsets"], [10])

        # Incompatible keyframe_pick / memory_selection combos must raise.
        parser = rollout.build_arg_parser()
        bad_args = parser.parse_args(
            ["--prompt", "a", "--output-dir", "/tmp/x", "--memory-selection", "recent", "--keyframe-pick", "shot_agent"]
        )
        with self.assertRaises(ValueError):
            rollout._effective_modes(bad_args)

        # Non-24 fps and cached-TE + CFG!=1 must fail loudly in main().
        with self.assertRaises(ValueError):
            rollout.main(["--prompt", "a", "--output-dir", "/tmp/x", "--fps", "30"])
        with self.assertRaises(ValueError):
            rollout.main(["--prompt", "a", "--output-dir", "/tmp/x", "--text-embed-root", "/tmp/te", "--cfg-scale", "4.0"])

        # release_case_slots frees RGB video frames and cached tensors.
        rollout.release_case_slots([slot0])
        self.assertEqual(slot0.video, [])
        self.assertIsNone(slot0.audio_latent)
        self.assertIsNone(slot0.tail_latent)

    def test_contract2_finalize_case_and_replay_route(self):
        import av

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            case_dir = root / "demo_case"
            case_dir.mkdir()
            frames0 = [Image.new("RGB", (64, 48), (30, 60, 120))] * 22
            frames1 = [Image.new("RGB", (64, 48), (200, 160, 40))] * 22
            audio = torch.zeros(2, round(22 / 24 * 32000))
            audio_lat = torch.zeros(2, 32, round(22 / 24 * 40))

            rollout.write_checked(frames0, audio, case_dir / "chunk_00.mp4", fps=24)
            rollout.write_checked(frames1, audio, case_dir / "chunk_01.mp4", fps=24)

            s0 = rollout.Slot(
                index=0, chunk_index=0, start_frame=0, frames=22, caption="c0",
                state="gen", video=frames0, audio=audio, audio_latent=audio_lat,
            )
            s0.slot_record = rollout._make_slot_record(
                s0, output_frames=22, state="ok", seq_len=1024, report={},
                audio_latent=audio_lat, audio=audio, backbone="base",
                cache_state=None, memory_record={"past": [], "boundary_tail": None},
                seconds=1.0, peak_vram_gib=None,
            )
            s1 = rollout.Slot(
                index=1, chunk_index=1, start_frame=22, frames=22, caption="c1",
                state="gen", video=frames1, audio=audio, audio_latent=audio_lat,
            )
            s1.slot_record = rollout._make_slot_record(
                s1, output_frames=22, state="ok", seq_len=2048,
                report={"keyframe_rows": 390, "boundary_tail_rows": 2730},
                audio_latent=audio_lat, audio=audio, backbone="lora",
                cache_state=None, memory_record={"past": [{"slot": 0}], "boundary_tail": {"slot": 0}},
                seconds=1.2, peak_vram_gib=None,
            )

            class Args:
                seed = 20260911
                fps = 24
                steps = 50
                cfg_scale = 1.0
                flow_shift = 12.0
                audio_flow_shift = 3.0
                memory_selection = "router"
                max_memory_chunks = 2
                empty_memory_backbone = "base"
                tail_clips = 1
                lora_path = None
                replay_routing_dir = None
                skip_stitch = False

            payload = rollout.finalize_case(
                "demo_case", case_dir, [s0, s1], args=Args(), canvas=(48, 64), agent=None
            )
            self.assertEqual(payload["case_id"], "demo_case")
            self.assertEqual(payload["stitched_frames"], 44)
            self.assertEqual([s["index"] for s in payload["slots"]], [0, 1])
            self.assertEqual([s["start_frame"] for s in payload["slots"]], [0, 22])
            self.assertEqual(payload["slots"][1]["keyframe_rows"], 390)
            self.assertEqual(payload["slots"][1]["boundary_tail_rows"], 2730)

            with av.open(str(case_dir / "rollout.mp4")) as container:
                nb_frames = sum(1 for _ in container.decode(video=0))
            self.assertEqual(nb_frames, 44)

            # Verify offline replay route loader.
            route_json = case_dir / "route.json"
            route_json.write_text(
                json.dumps(
                    {
                        "schema_version": "omni-history-route-v2",
                        "target_chunk_id": 1,
                        "selected_chunk_ids": [0],
                        "keyframe_per_shot": {"0": [{"shot": 0, "frame": 5}]},
                    }
                ),
                encoding="utf-8",
            )
            replayed = gdma_router.load_replay_route(
                route_json,
                target_chunk_id=1,
                available_chunk_ids=[0],
                max_memory_chunks=2,
                slot_frames_by_id={0: 22},
            )
            self.assertEqual(replayed.selected_chunk_ids, (0,))
            self.assertEqual(replayed.keyframes[0], ((0, 5),))
            with self.assertRaises(gdma_router.RouteRejected):
                gdma_router.load_replay_route(
                    route_json,
                    target_chunk_id=1,
                    available_chunk_ids=[0],
                    max_memory_chunks=2,
                    slot_frames_by_id={0: 4},
                )


class ExportLoraTests(unittest.TestCase):
    def test_synthetic_export_roundtrip_strips_prefixes_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "src_ckpt.safetensors"
            dst = pathlib.Path(tmp) / "clean_lora.safetensors"
            raw = {
                "dit.blocks.0.attn.qkv_proj.lora_A.default.weight": torch.randn(8, 16, dtype=torch.bfloat16),
                "dit.blocks.0.attn.qkv_proj.lora_B.default.weight": torch.randn(32, 8, dtype=torch.bfloat16),
                "dit.blocks.0.mlp.fc1.lora_A.default.weight": torch.randn(8, 16, dtype=torch.bfloat16),
                "dit.blocks.0.mlp.fc1.lora_B.default.weight": torch.randn(24, 8, dtype=torch.bfloat16),
            }
            save_file(raw, str(src), metadata={"format": "pt", "private_run": "/secret/path"})

            summary = export_lora.export_lora(src, dst, write_sha256=True, verify_diffsynth=True)
            self.assertEqual(summary["tensor_count"], 4)
            self.assertEqual(summary["module_count"], 2)
            self.assertFalse(summary["metadata_present"])

            header = export_lora.read_safetensors_header(dst)
            self.assertNotIn("__metadata__", header)
            self.assertEqual(len(header), 4)
            for key in header:
                self.assertFalse(key.startswith("dit."))
                self.assertNotIn(".default", key)

            sha_file = pathlib.Path(tmp) / "SHA256SUMS.txt"
            self.assertTrue(sha_file.is_file())
            self.assertEqual(sha_file.read_text(encoding="utf-8").strip(), f"{summary['sha256']}  {dst.name}")

    def test_released_cinelong_full_lora_header_and_loader_compatibility(self):
        env_path = os.environ.get("CINELONG_RELEASE_LORA_PATH", "").strip()
        if not env_path:
            self.skipTest("CINELONG_RELEASE_LORA_PATH not set")
        release_path = pathlib.Path(env_path)
        if not release_path.is_file():
            self.skipTest(f"released LoRA not found at {release_path}")

        header = export_lora.read_safetensors_header(release_path)
        self.assertNotIn("__metadata__", header)
        self.assertEqual(len(header), 400)
        for key, info in header.items():
            self.assertFalse(key.startswith("dit."), f"unexpected dit. prefix in {key}")
            self.assertNotIn(".default", key, f"unexpected .default in {key}")
            self.assertTrue(key.startswith("blocks."), f"unexpected key prefix: {key}")
            self.assertEqual(info["dtype"], "BF16")

        # Verify MiniMaxH3LoRALoader converts all 400 keys cleanly on meta device.
        meta_sd = {
            key: torch.empty(info["shape"], dtype=torch.bfloat16, device="meta")
            for key, info in header.items()
        }
        converted = MiniMaxH3LoRALoader(device="meta", torch_dtype=torch.bfloat16).convert_state_dict(meta_sd)
        self.assertEqual(len(converted), 400)
        self.assertEqual(set(converted.keys()), set(meta_sd.keys()))

        # Verify every LoRA module matches MiniMaxH3DiT linear layers and shapes on meta device.
        from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT

        with torch.device("meta"):
            dit = MiniMaxH3DiT()
        dit_linears = {name: mod for name, mod in dit.named_modules() if isinstance(mod, torch.nn.Linear)}
        lora_modules = {k[: -len(".lora_A.weight")] for k in converted if k.endswith(".lora_A.weight")}
        self.assertEqual(len(lora_modules), 200)
        for mod_name in lora_modules:
            self.assertIn(mod_name, dit_linears)
            linear = dit_linears[mod_name]
            a_shape = converted[f"{mod_name}.lora_A.weight"].shape
            b_shape = converted[f"{mod_name}.lora_B.weight"].shape
            self.assertEqual(a_shape[1], linear.in_features)
            self.assertEqual(b_shape[0], linear.out_features)
            self.assertEqual(a_shape[0], b_shape[1])

    def test_vram_limit_arg_and_resolution(self):
        parser = rollout.build_arg_parser()
        args = parser.parse_args(["--output-dir", "/tmp/out", "--vram-limit", "64"])
        self.assertEqual(args.vram_limit, 64.0)
        self.assertEqual(rollout.resolve_vram_limit(args, "cuda"), 64.0)
        args_full = parser.parse_args(["--output-dir", "/tmp/out"])
        self.assertIsNone(rollout.resolve_vram_limit(args_full, "cuda"))
        args_bad = parser.parse_args(["--output-dir", "/tmp/out", "--vram-limit", "0"])
        with self.assertRaises(ValueError):
            rollout.resolve_vram_limit(args_bad, "cuda")

    def test_load_lora_checked_enables_unfused_hotloading(self):
        from safetensors.torch import save_file

        class _FakeLinear(torch.nn.Linear):
            def __init__(self, name):
                super().__init__(8, 8, bias=False)
                self.name = name
                self.lora_A_weights = []
                self.lora_B_weights = []

        class _FakeDiT(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([torch.nn.Module()])
                self.blocks[0].attn = torch.nn.Module()
                self.blocks[0].attn.qkv_proj = _FakeLinear("blocks.0.attn.qkv_proj")
                self.vram_management_enabled = False

        class _FakePipe:
            torch_dtype = torch.bfloat16
            lora_loader = MiniMaxH3LoRALoader

            def __init__(self):
                self.dit = _FakeDiT()
                self.hotload_enabled = False
                self.last_hotload_arg = None

            def enable_lora_hot_loading(self, model):
                self.hotload_enabled = True
                model.vram_management_enabled = True
                return model

            def load_lora(self, module, path, alpha=1.0, hotload=None):
                self.last_hotload_arg = hotload
                module.blocks[0].attn.qkv_proj.lora_A_weights.append(torch.ones(2, 8))
                module.blocks[0].attn.qkv_proj.lora_B_weights.append(torch.ones(8, 2))

        pipe = _FakePipe()
        with tempfile.TemporaryDirectory() as tmp:
            lora_path = pathlib.Path(tmp) / "tiny.safetensors"
            save_file(
                {
                    "blocks.0.attn.qkv_proj.lora_A.weight": torch.randn(2, 8, dtype=torch.bfloat16),
                    "blocks.0.attn.qkv_proj.lora_B.weight": torch.ones(8, 2, dtype=torch.bfloat16),
                },
                str(lora_path),
            )
            patched = rollout.load_lora_checked(pipe, lora_path, alpha=1.0, expected_modules=1)
        self.assertEqual(patched, 1)
        self.assertTrue(pipe.hotload_enabled)
        self.assertTrue(pipe.last_hotload_arg)


if __name__ == "__main__":
    unittest.main()
