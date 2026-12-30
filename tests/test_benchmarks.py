"""Unit tests for CineLong benchmark suites, validator CLI, and target derivation."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_ROOT = REPO_ROOT / "benchmarks"
VALIDATOR_SCRIPT = BENCHMARKS_ROOT / "validate_benchmarks.py"
SELECT_TARGETS_SCRIPT = BENCHMARKS_ROOT / "cinelong_longer_15" / "select_targets.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestBenchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = _load_module("validate_benchmarks", VALIDATOR_SCRIPT)
        cls.selector = _load_module("select_targets", SELECT_TARGETS_SCRIPT)

    def test_validate_benchmarks_cli_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", str(VALIDATOR_SCRIPT), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        report = json.loads(proc.stdout)
        self.assertTrue(report["ok"], msg=report.get("errors"))
        self.assertEqual(report["n_errors"], 0)
        self.assertEqual(report["hygiene"]["violations"], 0)
        self.assertGreaterEqual(report["hygiene"]["files_scanned"], 58)

        b30 = report["suites"]["cinelong_bench_30"]
        self.assertEqual(b30["cases"], 30)
        self.assertEqual(b30["chunks"], 300)
        self.assertEqual(b30["shots"], 928)
        self.assertEqual(b30["dialogue_lines"], 558)
        self.assertEqual(b30["bgr_targets"], 30)
        self.assertEqual(b30["bgr_cases"], 10)
        self.assertEqual(b30["sbr_targets"], 52)
        self.assertEqual(b30["sbr_cases"], 11)

        l15 = report["suites"]["cinelong_longer_15"]
        self.assertEqual(l15["cases"], 15)
        self.assertEqual(l15["chunks"], 350)
        self.assertEqual(l15["shots"], 1120)
        self.assertEqual(l15["dialogue_lines"], 657)
        self.assertEqual(l15["bgr_targets"], 35)
        self.assertEqual(l15["bgr_cases"], 15)
        self.assertEqual(l15["bgr_buckets"], {"beyond_horizon": 20, "within_horizon": 15})
        self.assertEqual(l15["sbr_targets"], 95)
        self.assertEqual(l15["sbr_cases"], 15)
        self.assertEqual(l15["sbr_designed"], 80)
        self.assertEqual(l15["sbr_control"], 15)
        self.assertEqual(
            l15["sbr_buckets"],
            {"beyond_horizon": 55, "control": 15, "within_horizon": 25},
        )
        self.assertEqual(
            l15["domains"],
            {
                "drama": 3,
                "interview_podcast": 3,
                "nature_doc": 3,
                "sports_fitness": 3,
                "travel_vlog": 3,
            },
        )

    def test_longer15_select_targets_reproduces_exact_targets(self) -> None:
        l15_dir = BENCHMARKS_ROOT / "cinelong_longer_15"
        with tempfile.TemporaryDirectory(prefix="cinelong_targets_") as tmp:
            out_dir = Path(tmp) / "targets"
            stats_path = Path(tmp) / "stats.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(SELECT_TARGETS_SCRIPT),
                    "--cases-dir",
                    str(l15_dir / "cases"),
                    "--manifest",
                    str(l15_dir / "eval_manifest.json"),
                    "--out",
                    str(out_dir),
                    "--stats-out",
                    str(stats_path),
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")

            # Exact byte-for-byte reproducibility against committed targets
            for fname in ("scene_return_targets.jsonl", "subject_mem_pairs.jsonl"):
                expected = (l15_dir / "targets" / fname).read_text(encoding="utf-8")
                actual = (out_dir / fname).read_text(encoding="utf-8")
                self.assertEqual(actual, expected, msg=f"Derived {fname} differs from committed targets")

            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(stats["n_cases"], 15)
            self.assertEqual(stats["bgr"]["total"], 35)
            self.assertEqual(stats["bgr"]["designed"], 35)
            self.assertEqual(stats["bgr"]["by_bucket"], {"beyond_horizon": 20, "within_horizon": 15})
            self.assertEqual(stats["sbr"]["total"], 95)
            self.assertEqual(stats["sbr"]["designed"], 80)
            self.assertEqual(stats["sbr"]["control"], 15)
            self.assertEqual(
                stats["sbr"]["by_bucket"],
                {"beyond_horizon": 55, "control": 15, "within_horizon": 25},
            )

    def test_longer15_horizon_invariance_130_vs_148(self) -> None:
        l15_dir = BENCHMARKS_ROOT / "cinelong_longer_15"
        bgr_148, sbr_148, _ = self.selector.derive_targets(
            l15_dir / "cases", l15_dir / "eval_manifest.json", horizon_sec=148.0
        )
        bgr_130, sbr_130, _ = self.selector.derive_targets(
            l15_dir / "cases", l15_dir / "eval_manifest.json", horizon_sec=130.0
        )
        self.assertEqual(bgr_148, bgr_130)
        self.assertEqual(sbr_148, sbr_130)

    def test_validator_detects_tampering_and_hygiene_leaks(self) -> None:
        # Check hygiene scanner catches absolute paths and IP tags directly
        bad_path = "/" + "root" + "/secret/video.mp4"
        bad_mount = "/" + "internal_mount" + "/dataset"
        bad_ip = "[Identified " + "IP: Example Actor]"
        self.assertTrue(self.validator.scan_text_hygiene(bad_path, "test.json"))
        self.assertTrue(self.validator.scan_text_hygiene(bad_mount, "test.json"))
        self.assertTrue(self.validator.scan_text_hygiene(bad_ip, "test.json"))

        # Check validator catches SHA-256 mismatch + hygiene leak on a temp copy
        with tempfile.TemporaryDirectory(prefix="cinelong_val_neg_") as tmp:
            tmp_root = Path(tmp) / "benchmarks"
            tmp_root.mkdir()
            shutil.copyfile(BENCHMARKS_ROOT / "LICENSE", tmp_root / "LICENSE")
            shutil.copyfile(BENCHMARKS_ROOT / "README.md", tmp_root / "README.md")
            shutil.copytree(BENCHMARKS_ROOT / "cinelong_bench_30", tmp_root / "cinelong_bench_30")

            # Tamper with README.md to break SHA-256 and inject an internal path
            tampered = tmp_root / "cinelong_bench_30" / "README.md"
            tampered.write_text(tampered.read_text(encoding="utf-8") + f"\n{bad_path}\n", encoding="utf-8")

            report = self.validator.validate_all(tmp_root, target="cinelong_bench_30")
            self.assertFalse(report["ok"])
            self.assertGreater(report["hygiene"]["violations"], 0)
            self.assertTrue(any("SHA-256 mismatch" in e for e in report["errors"]))

    def test_eval_common_manifest_loader_compatibility(self) -> None:
        if not (REPO_ROOT / "eval" / "common" / "manifest.py").is_file():
            self.skipTest("eval.common.manifest not present")
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from eval.common.manifest import load_manifest, load_recall_targets

        c30 = load_manifest("bench30")
        self.assertEqual(len(c30), 30)
        self.assertEqual(sum(len(c.chunks) for c in c30.values()), 300)
        self.assertEqual(len(load_recall_targets("bgr", "bench30")), 30)
        self.assertEqual(len(load_recall_targets("sbr", "bench30")), 52)

        l15 = load_manifest("longer15")
        self.assertEqual(len(l15), 15)
        self.assertEqual(sum(len(c.chunks) for c in l15.values()), 350)
        self.assertEqual(len(load_recall_targets("bgr", "longer15")), 35)
        self.assertEqual(len(load_recall_targets("sbr", "longer15")), 95)


if __name__ == "__main__":
    unittest.main()
