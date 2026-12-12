#!/usr/bin/env python3
"""Verification suite for `.github/scripts/affected_scope.py`.

Validates that `load_workspace_graph` matches `cargo metadata --no-deps` on the
live Cosmos workspace and checks package/target scoping across docs, binary UI,
integration tests, benchmarks, cross-directory assets, mid-tier crates,
15-minute PR test budgeting, and fail-closed fallback paths.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import affected_scope  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parents[1]


class AffectedScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = affected_scope.load_workspace_graph(REPO_ROOT)

    def test_workspace_graph_matches_cargo_metadata(self) -> None:
        raw = subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--manifest-path",
                str(REPO_ROOT / "Cargo.toml"),
                "--no-deps",
                "--format-version",
                "1",
            ],
            text=True,
        )
        meta = json.loads(raw)
        ws_ids = set(meta["workspace_members"])
        id_to_name = {pkg["id"]: pkg["name"] for pkg in meta["packages"] if pkg["id"] in ws_ids}
        meta_pkgs = set(id_to_name.values())
        self.assertEqual(set(self.graph.packages), meta_pkgs)

        for pkg in meta["packages"]:
            if pkg["id"] not in ws_ids:
                continue
            name = pkg["name"]
            expected_runtime: set[str] = set()
            expected_dev: set[str] = set()
            for dep in pkg["dependencies"]:
                if dep.get("path") is None:
                    continue
                dep_name = dep["name"]
                if dep_name not in meta_pkgs or dep_name == name:
                    continue
                if dep.get("kind") == "dev":
                    expected_dev.add(dep_name)
                else:
                    expected_runtime.add(dep_name)
            info = self.graph.packages[name]
            self.assertEqual(set(info.runtime_deps), expected_runtime, f"runtime deps mismatch for {name}")
            self.assertEqual(set(info.dev_deps), expected_dev, f"dev deps mismatch for {name}")

    def test_docs_and_specs_skip_all_jobs(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph,
            [
                "./AGENTS.md",
                "CLAUDE.md",
                ".gitignore",
                "LICENSE",
                "LICENSE-APACHE",
                "LICENSE-MIT",
                "specs/05-rendering-pipeline.md",
                "specs/10-testing-quality-and-tooling.md",
                ".github/workflows/nightly.yml",
                ".github/workflows/release.yml",
                ".github/workflows/dep-check.yml",
            ],
        )
        self.assertFalse(plan["full_workspace"])
        self.assertEqual(plan["affected_packages"], [])
        self.assertFalse(plan["run_fmt"])
        self.assertFalse(plan["run_lint"])
        self.assertFalse(plan["run_test"])

    def test_root_binary_only_ui_edit_isolates_to_bin_cosmos(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph,
            ["src/ui/hud/mod.rs", "src/app.rs", "assets/triangle_test.gltf"],
        )
        self.assertFalse(plan["full_workspace"])
        self.assertEqual(plan["affected_packages"], ["cosmos"])
        self.assertTrue(plan["run_fmt"])
        self.assertTrue(plan["run_lint"])
        self.assertTrue(plan["run_test"])
        self.assertIsNone(plan["doctest_cmd"])
        self.assertEqual(plan["determinism_cmds"], [])
        self.assertEqual(
            plan["nextest_cmds"],
            [["cargo", "nextest", "run", "-p", "cosmos", "--bin", "cosmos", "--no-tests", "warn"]],
        )

    def test_single_integration_test_edit_isolates_to_that_test_binary(self) -> None:
        plan = affected_scope.compute_affected_scope(self.graph, ["tests/i18n.rs"])
        self.assertEqual(plan["affected_packages"], ["cosmos"])
        self.assertIsNone(plan["doctest_cmd"])
        self.assertEqual(plan["determinism_cmds"], [])
        self.assertEqual(
            plan["nextest_cmds"],
            [["cargo", "nextest", "run", "-p", "cosmos", "--test", "i18n", "--no-tests", "warn"]],
        )

    def test_benchmark_only_edit_runs_bench_clippy_and_skips_nextest(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph,
            ["benches/ray_march.rs", "assets/scripts/benchmark_processor.py"],
        )
        self.assertEqual(plan["affected_packages"], ["cosmos"])
        self.assertTrue(plan["run_fmt"])
        self.assertTrue(plan["run_lint"])
        self.assertFalse(plan["run_test"])
        self.assertEqual(
            plan["clippy_cmds"][0][:8],
            ["cargo", "clippy", "-p", "cosmos", "--bench", "ray_march", "--bench", "script_runtime"],
        )

    def test_shader_asset_edit_propagates_only_through_render_dependents(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph,
            ["assets/shaders/raymarch.wgsl"],
        )
        self.assertFalse(plan["run_fmt"])
        self.assertEqual(
            plan["affected_packages"],
            ["cosmos", "cosmos-render", "cosmos-test-harness"],
        )
        self.assertTrue(plan["test_needs_vulkan"])
        self.assertEqual(
            plan["nextest_cmds"],
            [
                [
                    "cargo",
                    "nextest",
                    "run",
                    "-p",
                    "cosmos-render",
                    "-p",
                    "cosmos-test-harness",
                    "--no-tests",
                    "warn",
                ],
                ["cargo", "nextest", "run", "-p", "cosmos", "--bins", "--tests", "--no-tests", "warn"],
            ],
        )

    def test_member_integration_test_edit_does_not_cascade_downstream(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph,
            ["render/tests/shaders_compile.rs"],
        )
        self.assertEqual(plan["affected_packages"], ["cosmos-render"])
        self.assertFalse(plan["lint_needs_alsa_udev"])
        self.assertFalse(plan["test_needs_alsa_udev"])
        self.assertTrue(plan["test_needs_vulkan"])
        self.assertEqual(
            plan["nextest_cmds"],
            [
                [
                    "cargo",
                    "nextest",
                    "run",
                    "-p",
                    "cosmos-render",
                    "--test",
                    "shaders_compile",
                    "--no-tests",
                    "warn",
                ]
            ],
        )

    def test_test_only_reaction_toml_skips_downstream_crates_and_native_deps(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph,
            ["assets/reactions.toml"],
        )
        self.assertFalse(plan["run_fmt"])
        self.assertEqual(plan["affected_packages"], ["cosmos-core", "cosmos-simulate"])
        self.assertFalse(plan["lint_needs_alsa_udev"])
        self.assertFalse(plan["test_needs_alsa_udev"])
        self.assertFalse(plan["test_needs_vulkan"])
        self.assertIsNone(plan["doctest_cmd"])

    def test_planet_edit_triggers_determinism_while_server_edit_only_runs_root_determinism(self) -> None:
        planet_plan = affected_scope.compute_affected_scope(
            self.graph,
            ["planet/src/generator.rs"],
        )
        self.assertIn("cosmos-planet", planet_plan["affected_packages"])
        self.assertEqual(len(planet_plan["determinism_cmds"]), 2)

        server_plan = affected_scope.compute_affected_scope(
            self.graph,
            ["server/src/lib.rs"],
        )
        self.assertEqual(server_plan["affected_packages"], ["cosmos", "cosmos-server"])

    def test_full_workspace_defers_heavy_cosmos_lib_unit_tests_to_nightly(self) -> None:
        for path in (
            "Cargo.lock",
            ".cargo/config.toml",
            ".rustfmt.toml",
            ".github/workflows/ci.yml",
            "assets/unmapped_new_asset.dat",
        ):
            plan = affected_scope.compute_affected_scope(self.graph, [path])
            self.assertTrue(plan["full_workspace"], f"{path} must trigger full workspace")
            self.assertEqual(len(plan["affected_packages"]), len(self.graph.packages))
            self.assertIn(
                ["cargo", "nextest", "run", "-p", "cosmos", "--bins", "--tests", "--no-tests", "warn"],
                plan["nextest_cmds"],
            )
            self.assertNotIn(
                ["cargo", "nextest", "run", "--workspace", "--no-tests", "warn"],
                plan["nextest_cmds"],
            )
            if path != "assets/unmapped_new_asset.dat":
                self.assertEqual(plan["unmapped_files"], [], f"{path} must be recognized explicitly")


if __name__ == "__main__":
    unittest.main()
