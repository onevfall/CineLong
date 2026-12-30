#!/usr/bin/env python
"""Export a CineLong LoRA checkpoint into clean DiffSynth-Studio safetensors format.

Key transform:
- Strips a leading ``dit.`` prefix if present.
- Removes the ``.default`` adapter segment (``.default.`` -> ``.``).
- Clears all safetensors ``__metadata__`` entries so no private metadata leaks.
- Atomically writes the destination file, verifies exact tensor count, shapes,
  dtypes, and bit-exact tensor values on readback, and writes ``SHA256SUMS.txt``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

import torch
from safetensors.torch import load_file, save_file


def export_key(src_key: str) -> str:
    """Convert an internal DiT LoRA tensor key to standard DiffSynth-Studio format."""
    key = src_key[len("dit.") :] if src_key.startswith("dit.") else src_key
    return key.replace(".default.", ".")


def read_safetensors_header(path) -> dict:
    """Read and parse only the JSON header of a ``.safetensors`` file."""
    path = pathlib.Path(path)
    with open(path, "rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        header_len = int.from_bytes(length_bytes, "little")
        header_bytes = handle.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"{path}: truncated safetensors JSON header")
    return json.loads(header_bytes.decode("utf-8"))


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def export_lora(
    src_path,
    dst_path,
    *,
    write_sha256: bool = True,
    verify_diffsynth: bool = False,
) -> dict:
    """Export ``src_path`` to ``dst_path`` and verify bit-exact parity on readback."""
    src = pathlib.Path(src_path)
    dst = pathlib.Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f"source LoRA checkpoint not found: {src}")

    src_state = load_file(str(src), device="cpu")
    if not src_state:
        raise ValueError(f"{src}: source checkpoint contains no tensors")

    converted: dict[str, torch.Tensor] = {}
    src_to_dst: dict[str, str] = {}
    for src_k, tensor in src_state.items():
        dst_k = export_key(src_k)
        if dst_k.startswith("dit.") or ".default." in dst_k or dst_k.endswith(".default"):
            raise ValueError(f"key transform failed to clean {src_k!r} -> {dst_k!r}")
        if not dst_k.endswith((".lora_A.weight", ".lora_B.weight")):
            raise ValueError(f"unexpected non-LoRA tensor key: {src_k!r} -> {dst_k!r}")
        if dst_k in converted:
            raise ValueError(f"duplicate target key after transform: {dst_k!r}")
        converted[dst_k] = tensor.contiguous()
        src_to_dst[src_k] = dst_k

    # Verify every lora_A has a paired lora_B and vice versa.
    a_modules = {k[: -len(".lora_A.weight")] for k in converted if k.endswith(".lora_A.weight")}
    b_modules = {k[: -len(".lora_B.weight")] for k in converted if k.endswith(".lora_B.weight")}
    if a_modules != b_modules:
        raise ValueError(
            f"unpaired LoRA tensors: only_A={sorted(a_modules - b_modules)[:5]}, "
            f"only_B={sorted(b_modules - a_modules)[:5]}"
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    try:
        # Omit metadata argument so the safetensors header contains zero __metadata__.
        save_file(converted, str(tmp_path))
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    # Readback header verification.
    header = read_safetensors_header(dst)
    if "__metadata__" in header:
        raise RuntimeError(
            f"exported file {dst} unexpectedly contains __metadata__: {header['__metadata__']!r}"
        )
    header_keys = set(header.keys())
    if header_keys != set(converted.keys()):
        raise RuntimeError(
            f"exported header key mismatch: expected {len(converted)}, got {len(header_keys)}"
        )

    # Readback tensor parity verification.
    reloaded = load_file(str(dst), device="cpu")
    if set(reloaded.keys()) != set(converted.keys()):
        raise RuntimeError("reloaded tensor key set differs from converted state dict")
    total_params = 0
    dtypes = set()
    for src_k, dst_k in src_to_dst.items():
        orig = src_state[src_k]
        got = reloaded[dst_k]
        if orig.shape != got.shape:
            raise RuntimeError(f"{dst_k}: shape mismatch {orig.shape} != {got.shape}")
        if orig.dtype != got.dtype:
            raise RuntimeError(f"{dst_k}: dtype mismatch {orig.dtype} != {got.dtype}")
        if not torch.equal(orig, got):
            raise RuntimeError(f"{dst_k}: bit-exact tensor parity check failed")
        total_params += int(got.numel())
        dtypes.add(str(got.dtype))

    if verify_diffsynth:
        from diffsynth.utils.lora.minimax_h3 import MiniMaxH3LoRALoader

        loader = MiniMaxH3LoRALoader(device="cpu", torch_dtype=torch.bfloat16)
        loaded_sd = loader.convert_state_dict(reloaded)
        if set(loaded_sd.keys()) != set(reloaded.keys()):
            raise RuntimeError(
                f"MiniMaxH3LoRALoader.convert_state_dict mismatch: "
                f"{len(loaded_sd)} != {len(reloaded)}"
            )

    digest = sha256_file(dst)
    sha_path = None
    if write_sha256:
        sha_path = dst.parent / "SHA256SUMS.txt"
        sha_tmp = dst.parent / f".SHA256SUMS.txt.{os.getpid()}.tmp"
        sha_tmp.write_text(f"{digest}  {dst.name}\n", encoding="utf-8")
        os.replace(sha_tmp, sha_path)

    return {
        "source": str(src),
        "destination": str(dst),
        "tensor_count": len(reloaded),
        "module_count": len(a_modules),
        "total_params": total_params,
        "dtypes": sorted(dtypes),
        "sha256": digest,
        "sha256_file": None if sha_path is None else str(sha_path),
        "metadata_present": "__metadata__" in header,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--src", required=True, help="Input LoRA .safetensors checkpoint.")
    parser.add_argument("--dst", required=True, help="Output clean DiffSynth-Studio .safetensors path.")
    parser.add_argument(
        "--no-sha256",
        action="store_true",
        help="Do not write SHA256SUMS.txt beside the exported weight.",
    )
    parser.add_argument(
        "--verify-diffsynth",
        action="store_true",
        help="Verify compatibility with DiffSynth-Studio MiniMaxH3LoRALoader.",
    )
    args = parser.parse_args(argv)

    summary = export_lora(
        args.src,
        args.dst,
        write_sha256=not args.no_sha256,
        verify_diffsynth=args.verify_diffsynth,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
