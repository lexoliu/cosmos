#!/usr/bin/env python3
"""Verification suite for `.github/scripts/affected_scope.py`.

Validates that `load_workspace_graph` matches `cargo metadata --no-deps` on the
live Cosmos workspace and checks package/target scoping across docs, binary UI,
integration tests, benchmarks, cross-directory assets, mid-tier crates,
PR test budgeting, and fail-closed fallback paths.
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

            expected_bins = sorted(
                t["name"] for t in pkg["targets"] if t.get("kind") == ["bin"]
            )
            expected_tests = sorted(
                t["name"]
                for t in pkg["targets"]
                if t.get("kind") == ["test"] and t.get("test", True) is not False
            )
            expected_benches = sorted(
                t["name"] for t in pkg["targets"] if t.get("kind") == ["bench"]
            )
            self.assertEqual(list(info.bin_names), expected_bins, f"bin targets mismatch for {name}")
            self.assertEqual(list(info.test_names), expected_tests, f"test targets mismatch for {name}")
            self.assertEqual(list(info.bench_names), expected_benches, f"bench targets mismatch for {name}")

    def _expected_root_fast_nextest_cmd(self, *, include_bins: bool = True) -> list[str]:
        cosmos = self.graph.packages["cosmos"]
        flags: list[str] = ["--bins"] if include_bins and cosmos.bin_names else []
        for test_name in cosmos.test_names:
            flags.extend(["--test", test_name])
        return ["cargo", "nextest", "run", "-p", "cosmos", *flags, "--no-tests", "warn"]

    def _assert_no_cosmos_lib_leak(self, plan: dict[str, object]) -> None:
        members = [cmd for job in plan["crates_shards"] for cmd in job["commands"]]
        for cmd in (*members, *plan["client_nextest_cmds"]):
            if "-p" in cmd and "cosmos" in cmd:
                # Cargo's `--tests` flag includes `[lib]` (`test = true`), so
                # root `cosmos` fast nextest commands must enumerate `--test`
                # targets explicitly instead of passing `--tests` or `--lib`.
                self.assertNotIn("--tests", cmd)
                self.assertNotIn("--lib", cmd)
                self.assertNotIn("--all-targets", cmd)
                self.assertTrue(
                    any(flag in cmd for flag in ("--bins", "--bin", "--test")),
                    f"bare `-p cosmos` would run `--lib`: {cmd}",
                )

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
        self.assertFalse(plan["run_test_crates"])
        self.assertFalse(plan["run_test_client"])

    def test_root_binary_only_ui_edit_isolates_to_bin_cosmos(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph,
            ["src/ui/hud/mod.rs", "src/app.rs", "assets/triangle_test.gltf"],
        )
        self.assertFalse(plan["full_workspace"])
        self.assertEqual(plan["affected_packages"], ["cosmos"])
        self.assertTrue(plan["run_fmt"])
        self.assertTrue(plan["run_lint"])
        self.assertFalse(plan["run_test_crates"])
        self.assertTrue(plan["run_test_client"])
        self.assertIsNone(plan["client_doctest_cmd"])
        self.assertEqual(plan["client_determinism_cmds"], [])
        self.assertEqual(
            plan["client_nextest_cmds"],
            [["cargo", "nextest", "run", "-p", "cosmos", "--bin", "cosmos", "--no-tests", "warn"]],
        )

    def test_single_integration_test_edit_isolates_to_that_test_binary(self) -> None:
        plan = affected_scope.compute_affected_scope(self.graph, ["tests/i18n.rs"])
        self.assertEqual(plan["affected_packages"], ["cosmos"])
        self.assertFalse(plan["run_test_crates"])
        self.assertTrue(plan["run_test_client"])
        self.assertIsNone(plan["client_doctest_cmd"])
        self.assertEqual(plan["client_determinism_cmds"], [])
        self.assertEqual(
            plan["client_nextest_cmds"],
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
        self.assertFalse(plan["run_test_crates"])
        self.assertFalse(plan["run_test_client"])
        self.assertEqual(
            plan["clippy_cmds"][0],
            [
                "cargo",
                "clippy",
                "-p",
                "cosmos",
                "--bench",
                "ray_march",
                "--bench",
                "script_runtime",
                "--",
                "-D",
                "warnings",
            ],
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
        self.assertTrue(plan["client_needs_vulkan"])
        self._assert_no_cosmos_lib_leak(plan)
        jobs = plan["crates_shards"]
        self.assertEqual(len(jobs), 8)
        for package, group in (("cosmos-render", jobs[:6]), ("cosmos-test-harness", jobs[6:])):
            for i, job in enumerate(group, 1):
                self.assertTrue(job["needs_vulkan"])
                self.assertFalse(job["needs_alsa_udev"])
                self.assertEqual(job["commands"], [[
                    "cargo", "nextest", "run", "-p", package,
                    "--no-tests", "warn", "--partition", f"count:{i}/{len(group)}",
                ]])
        self.assertEqual(
            plan["client_nextest_cmds"],
            [self._expected_root_fast_nextest_cmd()],
        )

    def test_water_and_server_targets_stay_in_separate_builds(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph, ["render/tests/gpu_atmo_water.rs", "server/src/lib.rs"]
        )
        server, *render = plan["crates_shards"]
        self.assertEqual(server["commands"], [
            ["cargo", "nextest", "run", "-p", "cosmos-server", "--no-tests", "warn"]
        ])
        self.assertEqual(len(render), 6)
        for i, job in enumerate(render, 1):
            self.assertTrue(job["needs_vulkan"])
            self.assertEqual(job["commands"], [[
                "cargo", "nextest", "run", "-p", "cosmos-render", "--test",
                "gpu_atmo_water", "--no-tests", "warn", "--partition", f"count:{i}/{len(render)}",
            ]])

    def test_member_integration_test_edit_does_not_cascade_downstream(self) -> None:
        plan = affected_scope.compute_affected_scope(
            self.graph,
            ["render/tests/shaders_compile.rs"],
        )
        self.assertEqual(plan["affected_packages"], ["cosmos-render"])
        self.assertFalse(plan["lint_needs_alsa_udev"])
        self.assertTrue(plan["run_test_crates"])
        job, = plan["crates_shards"]
        self.assertFalse(job["needs_alsa_udev"])
        self.assertTrue(job["needs_vulkan"])
        self.assertFalse(plan["run_test_client"])
        self.assertEqual(
            job["commands"],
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
        job, = plan["crates_shards"]
        self.assertFalse(job["needs_alsa_udev"])
        self.assertFalse(job["needs_vulkan"])
        self.assertTrue(plan["run_test_crates"])
        self.assertFalse(plan["run_test_client"])
        self.assertIsNone(job["doctest"])

    def test_presenter_and_golden_edits_only_build_the_harness(self) -> None:
        for path in ("test-harness/tests/render_present.rs", "tests/golden/first_voxel.png"):
            with self.subTest(path=path):
                plan = affected_scope.compute_affected_scope(self.graph, [path])
                self.assertEqual(plan["affected_packages"], ["cosmos-test-harness"])
                self.assertFalse(plan["run_test_client"])
                group = plan["crates_shards"]
                self.assertEqual(len(group), 2)
                for i, job in enumerate(group, 1):
                    self.assertTrue(job["needs_vulkan"])
                    self.assertFalse(job["needs_alsa_udev"])
                    self.assertEqual(job["commands"], [[
                        "cargo", "nextest", "run", "-p", "cosmos-test-harness",
                        "--test", "render_present", "--no-tests", "warn",
                        "--partition", f"count:{i}/{len(group)}",
                    ]])

    def test_presentation_assets_select_all_presentation_checks(self) -> None:
        for path, (packages, _) in affected_scope.TOML_ASSET_CONSUMERS.items():
            if "cosmos-test-harness" not in packages:
                continue
            with self.subTest(path=path):
                plan = affected_scope.compute_affected_scope(self.graph, [path])
                self.assertEqual(
                    [job["label"] for job in plan["crates_shards"]
                     if any("cosmos-test-harness" in cmd for cmd in job["commands"])],
                    ["presentation (1/2)", "presentation (2/2)"],
                )

    def test_material_registry_runs_its_rendering_consumers(self) -> None:
        plan = affected_scope.compute_affected_scope(self.graph, ["assets/materials.toml"])
        targets = {
            arg
            for job in plan["crates_shards"]
            for cmd in job["commands"]
            if "cosmos-render" in cmd
            for prev, arg in zip(cmd, cmd[1:])
            if prev == "--test"
        }
        self.assertEqual(targets, {"gpu_atmo_water", "gpu_pbr_sss"})

    def test_member_docs_run_once_with_the_packages_already_built(self) -> None:
        plan = affected_scope.compute_affected_scope(self.graph, ["Cargo.lock"])
        tested = []
        for job in plan["crates_shards"]:
            if not job["doctest"]:
                continue
            self.assertEqual(job["doctest"][:3], ["cargo", "test", "--doc"])
            libraries = job["doctest"][4::2]
            tested.extend(libraries)
            for library in libraries:
                self.assertTrue(any(library in cmd for cmd in job["commands"]))
        self.assertCountEqual(tested, [
            name for name, pkg in self.graph.packages.items()
            if name != "cosmos" and pkg.doctest_enabled
        ])

    def test_planet_edit_triggers_determinism_on_both_test_jobs(self) -> None:
        planet_plan = affected_scope.compute_affected_scope(
            self.graph,
            ["planet/src/generator.rs"],
        )
        self.assertIn("cosmos-planet", planet_plan["affected_packages"])
        self.assertEqual(len(planet_plan["crates_determinism_cmds"]), 1)
        self.assertEqual(len(planet_plan["client_determinism_cmds"]), 1)

        server_plan = affected_scope.compute_affected_scope(
            self.graph,
            ["server/src/lib.rs"],
        )
        self.assertEqual(server_plan["affected_packages"], ["cosmos", "cosmos-server"])

    def test_full_workspace_defers_heavy_cosmos_lib_unit_tests_to_nightly(self) -> None:
        expected_root_cmd = self._expected_root_fast_nextest_cmd()
        self.assertGreater(len(self.graph.packages["cosmos"].test_names), 0)
        for path in (
            "Cargo.lock",
            ".cargo/config.toml",
            ".rustfmt.toml",
            ".github/workflows/ci.yml",
            ".github/scripts/affected_scope.py",
            "src/lib.rs",
            "assets/unmapped_new_asset.dat",
        ):
            plan = affected_scope.compute_affected_scope(self.graph, [path])
            if path not in {"src/lib.rs"}:
                self.assertTrue(plan["full_workspace"], f"{path} must trigger full workspace")
                self.assertEqual(len(plan["affected_packages"]), len(self.graph.packages))
                self.assertTrue(plan["run_test_crates"])
                jobs = plan["crates_shards"]
                self.assertEqual(len(jobs), 10)
                partitions = {}
                for job in jobs:
                    command, = job["commands"]
                    self.assertEqual(command[-2], "--partition")
                    for package, flag in zip(command[1:], command):
                        if flag == "-p":
                            partitions.setdefault(package, []).append(command[-1])
                self.assertEqual(set(partitions), set(self.graph.packages) - {"cosmos"})
                for name, parts in partitions.items():
                    count = 6 if name == "cosmos-render" else 2
                    self.assertEqual(parts, [f"count:{i}/{count}" for i in range(1, count + 1)])
            self.assertTrue(plan["run_test_client"])
            self._assert_no_cosmos_lib_leak(plan)
            for cmd in plan["clippy_cmds"]:
                self.assertEqual(cmd[-3:], ["--", "-D", "warnings"])
                self.assertNotIn("-A", cmd)
            self.assertEqual(plan["client_nextest_cmds"], [expected_root_cmd])
            for job in plan["crates_shards"]:
                self.assertTrue(all("--workspace" not in cmd for cmd in job["commands"]))
            if path != "assets/unmapped_new_asset.dat":
                self.assertEqual(plan["unmapped_files"], [], f"{path} must be recognized explicitly")

    def test_root_shared_integration_test_helper_does_not_leak_cosmos_lib(self) -> None:
        plan = affected_scope.compute_affected_scope(self.graph, ["tests/common/mod.rs"])
        self.assertFalse(plan["full_workspace"])
        self.assertEqual(plan["affected_packages"], ["cosmos"])
        self.assertFalse(plan["run_test_crates"])
        self.assertTrue(plan["run_test_client"])
        self.assertIsNone(plan["client_doctest_cmd"])
        self._assert_no_cosmos_lib_leak(plan)
        self.assertEqual(
            plan["client_nextest_cmds"],
            [self._expected_root_fast_nextest_cmd(include_bins=False)],
        )
        self.assertEqual(
            plan["client_determinism_cmds"],
            [
                [
                    "cargo",
                    "nextest",
                    "run",
                    "-p",
                    "cosmos",
                    "--test",
                    "test_harness_foundations",
                    "-E",
                    "test(/deterministic/)",
                    "--no-tests",
                    "fail",
                ]
            ],
        )


if __name__ == "__main__":
    unittest.main()
