#!/usr/bin/env python
"""Local HTTP scoring server for HPSv3 candidate keyframe quality pruning.

Runs HPSv3 in an isolated Python environment (e.g. with its own transformers
version) so the main MiniMax-H3 rollout process only talks to it via stdlib
HTTP requests. Defaults to binding ``127.0.0.1`` for local-only access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8712
DEFAULT_BATCH = 16


def weights_fingerprint(path) -> str:
    """Digest the safetensors JSON header to fingerprint weights without reading GBs."""
    path = pathlib.Path(path)
    with open(path, "rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        header = handle.read(length)
    return f"header:{hashlib.sha256(header).hexdigest()[:16]}"


class HPSv3Scorer:
    """Resident HPSv3 reward model serialized behind a thread lock."""

    def __init__(
        self,
        *,
        config_path: str,
        checkpoint_path: str,
        device: str = "cuda",
        batch_size: int = DEFAULT_BATCH,
    ):
        import transformers
        from hpsv3 import HPSv3RewardInferencer

        self.config_path = str(config_path)
        self.checkpoint_path = str(checkpoint_path)
        self.batch_size = int(batch_size)
        self.transformers_version = transformers.__version__
        started = time.time()
        self.inferencer = HPSv3RewardInferencer(
            config_path=self.config_path,
            checkpoint_path=self.checkpoint_path,
            device=device,
        )
        self.fingerprint = weights_fingerprint(self.checkpoint_path)
        self.load_time_sec = round(time.time() - started, 1)
        self.lock = threading.Lock()
        print(
            f"[hpsv3] loaded {self.checkpoint_path} in {self.load_time_sec}s "
            f"fingerprint={self.fingerprint} transformers={self.transformers_version}",
            flush=True,
        )

    def score(self, image_paths, prompts) -> dict:
        """Score every image against its prompt and return ``{mu, sigma, model, usage}``."""
        mu, sigma = [], []
        started = time.time()
        with self.lock:
            for begin in range(0, len(image_paths), self.batch_size):
                images = image_paths[begin : begin + self.batch_size]
                texts = prompts[begin : begin + self.batch_size]
                rewards = self.inferencer.reward(prompts=texts, image_paths=images)
                for reward in rewards:
                    mu.append(float(reward[0]))
                    sigma.append(float(reward[1]) if len(reward) > 1 else float("nan"))
        return {
            "mu": mu,
            "sigma": sigma,
            "model": f"hpsv3:{self.fingerprint}",
            "usage": {
                "images": len(image_paths),
                "batch_size": self.batch_size,
                "latency_sec": round(time.time() - started, 2),
            },
        }


def make_handler(scorer: HPSv3Scorer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003
            print(f"[hpsv3] {self.address_string()} {fmt % args}", flush=True)

        def _reply(self, status: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") != "/health":
                self._reply(404, {"error": f"unknown path {self.path}"})
                return
            self._reply(
                200,
                {
                    "status": "ok",
                    "backend": "hpsv3",
                    "checkpoint_path": scorer.checkpoint_path,
                    "config_path": scorer.config_path,
                    "fingerprint": scorer.fingerprint,
                    "transformers": scorer.transformers_version,
                    "batch_size": scorer.batch_size,
                    "load_time_sec": scorer.load_time_sec,
                },
            )

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/score":
                self._reply(404, {"error": f"unknown path {self.path}"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                paths = list(request["image_paths"])
            except (ValueError, KeyError, TypeError) as error:
                self._reply(400, {"error": f"bad request: {error}"})
                return
            prompts = request.get("prompts")
            if prompts is None:
                prompts = [request.get("prompt", "")] * len(paths)
            if len(prompts) != len(paths):
                self._reply(400, {"error": f"{len(paths)} images but {len(prompts)} prompts"})
                return
            missing = [path for path in paths if not pathlib.Path(path).exists()]
            if missing:
                self._reply(400, {"error": f"not found on scorer host: {missing[:3]}"})
                return
            try:
                self._reply(200, scorer.score(paths, list(prompts)))
            except Exception as error:  # noqa: BLE001
                print(f"[hpsv3] scoring failed: {type(error).__name__}: {error}", flush=True)
                self._reply(500, {"error": f"{type(error).__name__}: {error}"})

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("HPSV3_CHECKPOINT"),
        required=not bool(os.environ.get("HPSV3_CHECKPOINT")),
        help="Path to HPSv3.safetensors (or set HPSV3_CHECKPOINT).",
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("HPSV3_CONFIG"),
        required=not bool(os.environ.get("HPSV3_CONFIG")),
        help="Path to HPSv3 YAML config (or set HPSV3_CONFIG).",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8712).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    args = parser.parse_args(argv)

    scorer = HPSv3Scorer(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(scorer))
    print(
        f"[hpsv3] serving on {args.host}:{args.port} (POST /score, GET /health)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[hpsv3] shutting down", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
