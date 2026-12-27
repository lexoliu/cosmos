#!/usr/bin/env python3
"""Exact package- and target-level affected-scope planner for Cosmos PR CI.

Reads Cargo workspace manifests (`Cargo.toml` and member `Cargo.toml` files)
plus `src/lib.rs` module declarations using Python's standard-library
`tomllib`, maps changed repository paths (including cross-directory `assets/**`
and `tests/golden/**` embeddings) to affected packages and Cargo targets, and
emits exact Clippy, Nextest, doc-test, and determinism commands sized to stay
within the per-job PR CI budgets.

The root `cosmos --lib` unit test binary (including the heavy world-prewarm
tests) and release-profile benchmark linking (`cargo bench --workspace --no-run`)
run in `.github/workflows/nightly.yml` so per-change CI stays fast; PR CI still
type-checks and Clippy-lints all affected targets (including `cosmos --lib` and
`benches/*.rs`) and executes all affected member crate tests, `cosmos --bin
cosmos` tests, integration tests (`tests/*.rs`), determinism checks, and
doc-tests.

Any unknown or unmapped path fails closed to the full workspace so newly added
crates, targets, or assets never silently bypass CI.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tomllib
from typing import Iterable

STRICT_CLIPPY_ARGS: tuple[str, ...] = ("-D", "warnings")

IGNORED_EXACT_PATHS: frozenset[str] = frozenset(
    {
        ".gitignore",
        ".github/CODEOWNERS",
        ".github/workflows/dep-check.yml",
        ".github/workflows/nightly.yml",
        ".github/workflows/release.yml",
        "AGENTS.md",
        "CLAUDE.md",
        "LICENSE",
        "LICENSE-APACHE",
        "LICENSE-MIT",
        "release-plz.toml",
    }
)

IGNORED_PREFIXES: tuple[str, ...] = (
    ".github/ISSUE_TEMPLATE/",
    ".github/PULL_REQUEST_TEMPLATE",
    "docs/",
    "specs/",
)

FULL_WORKSPACE_EXACT_PATHS: frozenset[str] = frozenset(
    {
        ".clippy.toml",
        ".rustfmt.toml",
        ".github/workflows/ci.yml",
        "Cargo.lock",
        "Cargo.toml",
        "clippy.toml",
        "rust-toolchain",
        "rust-toolchain.toml",
        "rustfmt.toml",
    }
)

FULL_WORKSPACE_PREFIXES: tuple[str, ...] = (
    ".cargo/",
    ".github/actions/",
    ".github/scripts/",
)

# Cross-directory asset embeddings verified against all `include_str!`,
# `include_bytes!`, `cosmos_asset!`, and golden test reads in the workspace:
#   value = (lib_packages, unit_test_only_packages)
TOML_ASSET_CONSUMERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "assets/achievements.toml": (("cosmos-compiled-assets",), ("cosmos-core", "cosmos")),
    "assets/behavior_trees.toml": (
        ("cosmos-compiled-assets", "cosmos-test-harness"),
        ("cosmos-core", "cosmos-planet"),
    ),
    "assets/biomes.toml": (
        ("cosmos-compiled-assets", "cosmos-test-harness"),
        ("cosmos-core", "cosmos-planet"),
    ),
    "assets/creatures.toml": (
        ("cosmos-compiled-assets", "cosmos-test-harness"),
        ("cosmos-core", "cosmos-planet"),
    ),
    "assets/crops.toml": (("cosmos-compiled-assets",), ("cosmos-core", "cosmos-industry")),
    "assets/items.toml": (("cosmos-compiled-assets",), ("cosmos-core", "cosmos-industry")),
    "assets/machines.toml": (("cosmos-compiled-assets",), ("cosmos-core", "cosmos-industry")),
    "assets/materials.toml": (
        ("cosmos-compiled-assets", "cosmos-test-harness"),
        (
            "cosmos-core",
            "cosmos-simulate",
            "cosmos-physics",
            "cosmos-industry",
            "cosmos-render",
        ),
    ),
    "assets/planets.toml": (
        ("cosmos-compiled-assets", "cosmos-test-harness"),
        ("cosmos-core", "cosmos-planet"),
    ),
    "assets/pois.toml": (
        ("cosmos-compiled-assets", "cosmos-test-harness"),
        ("cosmos-core", "cosmos-planet"),
    ),
    "assets/reactions.toml": ((), ("cosmos-core", "cosmos-simulate")),
    "assets/recipes.toml": (("cosmos-compiled-assets",), ("cosmos-core", "cosmos")),
    "assets/vegetation.toml": (
        ("cosmos-compiled-assets", "cosmos-test-harness"),
        ("cosmos-core", "cosmos-planet"),
    ),
}

MOD_DECL_RE = re.compile(r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")


@dataclass(frozen=True)
class PackageInfo:
    name: str
    rel_dir: str  # "." for root package, member path otherwise
    has_lib: bool
    doctest_enabled: bool
    bin_names: tuple[str, ...]
    test_names: tuple[str, ...]
    bench_names: tuple[str, ...]
    runtime_deps: frozenset[str]
    dev_deps: frozenset[str]


@dataclass
class TargetSelection:
    all_targets: bool = False
    lib_changed: bool = False
    lib_unit_tests: bool = False
    bins: set[str] = field(default_factory=set)
    all_integration_tests: bool = False
    integration_tests: set[str] = field(default_factory=set)
    all_benches: bool = False
    benches: set[str] = field(default_factory=set)

    def mark_all(self, *, lib_changed: bool = True) -> None:
        self.all_targets = True
        if lib_changed:
            self.lib_changed = True

    def has_any_compile_target(self) -> bool:
        return bool(
            self.all_targets
            or self.lib_changed
            or self.lib_unit_tests
            or self.bins
            or self.all_integration_tests
            or self.integration_tests
            or self.all_benches
            or self.benches
        )

    def has_any_test_target(self, *, defer_lib_unit_tests: bool = False) -> bool:
        include_lib = not defer_lib_unit_tests
        return bool(
            self.all_targets
            or (include_lib and (self.lib_changed or self.lib_unit_tests))
            or self.bins
            or self.all_integration_tests
            or self.integration_tests
        )


@dataclass(frozen=True)
class WorkspaceGraph:
    packages: dict[str, PackageInfo]
    dir_to_package: dict[str, str]
    root_package: str
    root_lib_modules: frozenset[str]
    runtime_rdeps: dict[str, frozenset[str]]
    dev_rdeps: dict[str, frozenset[str]]
    all_deps_closure: dict[str, frozenset[str]]
    runtime_deps_closure: dict[str, frozenset[str]]


def _parse_workspace_deps(table: dict[str, object], workspace_dirs: dict[Path, str], pkg_dir: Path) -> set[str]:
    found: set[str] = set()
    for _, spec in table.items():
        if isinstance(spec, dict) and "path" in spec:
            target_dir = (pkg_dir / str(spec["path"])).resolve()
            if target_dir in workspace_dirs:
                found.add(workspace_dirs[target_dir])
    return found


def _discover_package(repo_root: Path, rel_dir: str) -> tuple[Path, dict[str, object], str]:
    pkg_dir = (repo_root if rel_dir == "." else repo_root / rel_dir).resolve()
    manifest_path = pkg_dir / "Cargo.toml"
    with manifest_path.open("rb") as fp:
        manifest = tomllib.load(fp)
    package_table = manifest.get("package")
    if not isinstance(package_table, dict) or "name" not in package_table:
        raise ValueError(f"Manifest {manifest_path} is missing [package].name")
    return pkg_dir, manifest, str(package_table["name"])


def _discover_bins(pkg_dir: Path, manifest: dict[str, object], pkg_name: str) -> tuple[str, ...]:
    bins: set[str] = set()
    raw_bins = manifest.get("bin")
    if isinstance(raw_bins, list):
        for entry in raw_bins:
            if isinstance(entry, dict) and "name" in entry:
                bins.add(str(entry["name"]))
    if manifest.get("package", {}).get("autobins", True) is not False:
        if (pkg_dir / "src" / "main.rs").is_file():
            bins.add(pkg_name)
        bins_dir = pkg_dir / "src" / "bin"
        if bins_dir.is_dir():
            for child in sorted(bins_dir.iterdir()):
                if child.is_file() and child.suffix == ".rs":
                    bins.add(child.stem)
                elif child.is_dir() and (child / "main.rs").is_file():
                    bins.add(child.name)
    return tuple(sorted(bins))


def _discover_tests(pkg_dir: Path, manifest: dict[str, object]) -> tuple[str, ...]:
    tests: set[str] = set()
    explicit_paths: set[Path] = set()
    raw_tests = manifest.get("test")
    if isinstance(raw_tests, list):
        for entry in raw_tests:
            if isinstance(entry, dict) and "name" in entry:
                if entry.get("test", True) is not False:
                    tests.add(str(entry["name"]))
                if "path" in entry:
                    explicit_paths.add((pkg_dir / str(entry["path"])).resolve())
    if manifest.get("package", {}).get("autotests", True) is not False:
        tests_dir = pkg_dir / "tests"
        if tests_dir.is_dir():
            for child in sorted(tests_dir.iterdir()):
                if child.is_file() and child.suffix == ".rs":
                    if child.resolve() not in explicit_paths:
                        tests.add(child.stem)
                elif child.is_dir() and (child / "main.rs").is_file():
                    if (child / "main.rs").resolve() not in explicit_paths:
                        tests.add(child.name)
    return tuple(sorted(tests))


def _discover_benches(pkg_dir: Path, manifest: dict[str, object]) -> tuple[str, ...]:
    benches: set[str] = set()
    raw_benches = manifest.get("bench")
    if isinstance(raw_benches, list):
        for entry in raw_benches:
            if isinstance(entry, dict) and "name" in entry:
                benches.add(str(entry["name"]))
    if manifest.get("package", {}).get("autobenches", True) is not False:
        benches_dir = pkg_dir / "benches"
        if benches_dir.is_dir():
            for child in sorted(benches_dir.iterdir()):
                if child.is_file() and child.suffix == ".rs":
                    benches.add(child.stem)
                elif child.is_dir() and (child / "main.rs").is_file():
                    benches.add(child.name)
    return tuple(sorted(benches))


def _parse_root_lib_modules(lib_rs: Path) -> frozenset[str]:
    if not lib_rs.is_file():
        return frozenset()
    modules: set[str] = set()
    for line in lib_rs.read_text(encoding="utf-8").splitlines():
        match = MOD_DECL_RE.match(line)
        if match:
            modules.add(match.group(1))
    return frozenset(modules)


def load_workspace_graph(repo_root: Path) -> WorkspaceGraph:
    repo_root = repo_root.resolve()
    root_dir, root_manifest, root_pkg_name = _discover_package(repo_root, ".")
    workspace_table = root_manifest.get("workspace")
    if not isinstance(workspace_table, dict):
        raise ValueError("Root Cargo.toml is missing [workspace]")
    members = [str(m) for m in workspace_table.get("members", [])]

    discovered: list[tuple[str, Path, dict[str, object], str]] = [(".", root_dir, root_manifest, root_pkg_name)]
    for member in members:
        pkg_dir, manifest, name = _discover_package(repo_root, member)
        discovered.append((member, pkg_dir, manifest, name))

    workspace_dirs = {pkg_dir: name for _, pkg_dir, _, name in discovered}

    packages: dict[str, PackageInfo] = {}
    dir_to_package: dict[str, str] = {}
    for rel_dir, pkg_dir, manifest, name in discovered:
        lib_table = manifest.get("lib")
        has_lib = isinstance(lib_table, dict) or (pkg_dir / "src" / "lib.rs").is_file()
        doctest_enabled = has_lib and (
            not isinstance(lib_table, dict) or lib_table.get("doctest", True) is not False
        )

        runtime_deps: set[str] = set()
        dev_deps: set[str] = set()
        for key in ("dependencies", "build-dependencies"):
            tbl = manifest.get(key)
            if isinstance(tbl, dict):
                runtime_deps |= _parse_workspace_deps(tbl, workspace_dirs, pkg_dir)
        dev_tbl = manifest.get("dev-dependencies")
        if isinstance(dev_tbl, dict):
            dev_deps |= _parse_workspace_deps(dev_tbl, workspace_dirs, pkg_dir)

        target_tbl = manifest.get("target")
        if isinstance(target_tbl, dict):
            for _, cfg_tbl in target_tbl.items():
                if isinstance(cfg_tbl, dict):
                    for key in ("dependencies", "build-dependencies"):
                        sub = cfg_tbl.get(key)
                        if isinstance(sub, dict):
                            runtime_deps |= _parse_workspace_deps(sub, workspace_dirs, pkg_dir)
                    sub_dev = cfg_tbl.get("dev-dependencies")
                    if isinstance(sub_dev, dict):
                        dev_deps |= _parse_workspace_deps(sub_dev, workspace_dirs, pkg_dir)

        runtime_deps.discard(name)
        dev_deps.discard(name)

        packages[name] = PackageInfo(
            name=name,
            rel_dir=rel_dir,
            has_lib=has_lib,
            doctest_enabled=doctest_enabled,
            bin_names=_discover_bins(pkg_dir, manifest, name),
            test_names=_discover_tests(pkg_dir, manifest),
            bench_names=_discover_benches(pkg_dir, manifest),
            runtime_deps=frozenset(runtime_deps),
            dev_deps=frozenset(dev_deps),
        )
        dir_to_package[rel_dir] = name

    runtime_rdeps_mut: dict[str, set[str]] = {name: set() for name in packages}
    dev_rdeps_mut: dict[str, set[str]] = {name: set() for name in packages}
    for pkg in packages.values():
        for dep in pkg.runtime_deps:
            runtime_rdeps_mut[dep].add(pkg.name)
        for dep in pkg.dev_deps:
            dev_rdeps_mut[dep].add(pkg.name)

    def forward_closure(start: str, *, include_dev_on_start: bool) -> frozenset[str]:
        seen = {start}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            edges = packages[cur].runtime_deps
            if cur == start and include_dev_on_start:
                edges = edges | packages[cur].dev_deps
            for nxt in edges:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return frozenset(seen)

    return WorkspaceGraph(
        packages=packages,
        dir_to_package=dir_to_package,
        root_package=root_pkg_name,
        root_lib_modules=_parse_root_lib_modules(repo_root / "src" / "lib.rs"),
        runtime_rdeps={k: frozenset(v) for k, v in runtime_rdeps_mut.items()},
        dev_rdeps={k: frozenset(v) for k, v in dev_rdeps_mut.items()},
        all_deps_closure={name: forward_closure(name, include_dev_on_start=True) for name in packages},
        runtime_deps_closure={name: forward_closure(name, include_dev_on_start=False) for name in packages},
    )


def _is_ignored_path(path: str) -> bool:
    if path in IGNORED_EXACT_PATHS:
        return True
    if any(path.startswith(prefix) for prefix in IGNORED_PREFIXES):
        return True
    if PurePosixPath(path).suffix.lower() == ".md":
        return True
    return False


def _is_full_workspace_path(path: str) -> bool:
    if path in FULL_WORKSPACE_EXACT_PATHS:
        return True
    return any(path.startswith(prefix) for prefix in FULL_WORKSPACE_PREFIXES)


def _propagate_lib_change(
    graph: WorkspaceGraph,
    selections: dict[str, TargetSelection],
    seed_pkg: str,
) -> None:
    runtime_seen = {seed_pkg}
    queue = deque([seed_pkg])
    while queue:
        cur = queue.popleft()
        selections[cur].mark_all(lib_changed=True)
        for dependent in sorted(graph.runtime_rdeps[cur]):
            if dependent not in runtime_seen:
                runtime_seen.add(dependent)
                queue.append(dependent)

    for lib_pkg in list(runtime_seen):
        for dev_dependent in sorted(graph.dev_rdeps[lib_pkg]):
            if dev_dependent not in runtime_seen:
                # A dev-dependency change affects all unit, integration, and
                # bench targets of `dev_dependent` without invalidating
                # `dev_dependent`'s own library downstream.
                selections[dev_dependent].mark_all(lib_changed=False)


def _normalize_repo_path(raw: str) -> str:
    path = raw.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def compute_affected_scope(
    graph: WorkspaceGraph,
    changed_files: Iterable[str],
    *,
    force_all: bool = False,
) -> dict[str, object]:
    normalized_files = sorted(
        {_normalize_repo_path(f) for f in changed_files if f and _normalize_repo_path(f)}
    )
    selections: dict[str, TargetSelection] = {
        name: TargetSelection() for name in sorted(graph.packages)
    }

    full_workspace = force_all
    needs_fmt = force_all
    unmapped_files: list[str] = []
    member_dirs = sorted(
        (d for d in graph.dir_to_package if d != "."),
        key=len,
        reverse=True,
    )

    for path in normalized_files:
        if path.endswith(".rs") or path in {"rustfmt.toml", ".rustfmt.toml"}:
            needs_fmt = True

        if _is_ignored_path(path):
            continue

        if _is_full_workspace_path(path):
            full_workspace = True
            needs_fmt = True
            continue

        # 1. Member crate directories (`<member>/...`).
        matched_member: str | None = None
        for member_dir in member_dirs:
            prefix = f"{member_dir}/"
            if path.startswith(prefix):
                matched_member = member_dir
                break

        if matched_member is not None:
            pkg_name = graph.dir_to_package[matched_member]
            pkg_info = graph.packages[pkg_name]
            subpath = path[len(matched_member) + 1 :]
            parts = PurePosixPath(subpath).parts
            if len(parts) == 2 and parts[0] == "tests" and parts[1].endswith(".rs"):
                selections[pkg_name].integration_tests.add(PurePosixPath(parts[1]).stem)
            elif parts and parts[0] == "tests":
                selections[pkg_name].all_integration_tests = True
            elif (
                len(parts) == 2
                and parts[0] == "benches"
                and parts[1].endswith(".rs")
                and PurePosixPath(parts[1]).stem in pkg_info.bench_names
            ):
                selections[pkg_name].benches.add(PurePosixPath(parts[1]).stem)
            elif parts and parts[0] == "benches":
                selections[pkg_name].all_benches = True
            else:
                _propagate_lib_change(graph, selections, pkg_name)
            continue

        # 2. Root package (`cosmos`) source, integration tests, and benchmarks.
        root_pkg = graph.root_package
        root_info = graph.packages[root_pkg]
        parts = PurePosixPath(path).parts
        if parts and parts[0] == "src":
            if len(parts) == 2 and parts[1] == "lib.rs":
                _propagate_lib_change(graph, selections, root_pkg)
            elif len(parts) == 2 and parts[1] == "main.rs":
                selections[root_pkg].bins.add(root_pkg)
            elif len(parts) >= 2:
                mod_name = PurePosixPath(parts[1]).stem if len(parts) == 2 else parts[1]
                if mod_name in graph.root_lib_modules:
                    _propagate_lib_change(graph, selections, root_pkg)
                else:
                    selections[root_pkg].bins.add(root_pkg)
            else:
                _propagate_lib_change(graph, selections, root_pkg)
            continue

        if path.startswith("tests/golden/"):
            selections[root_pkg].integration_tests.add("render_present")
            continue

        if parts and parts[0] == "tests":
            if len(parts) == 2 and parts[1].endswith(".rs"):
                selections[root_pkg].integration_tests.add(PurePosixPath(parts[1]).stem)
            else:
                selections[root_pkg].all_integration_tests = True
            continue

        if parts and parts[0] == "benches":
            if (
                len(parts) == 2
                and parts[1].endswith(".rs")
                and PurePosixPath(parts[1]).stem in root_info.bench_names
            ):
                selections[root_pkg].benches.add(PurePosixPath(parts[1]).stem)
            else:
                selections[root_pkg].all_benches = True
            continue

        # 3. Cross-directory assets (`assets/**`).
        if path.startswith("assets/shaders/"):
            _propagate_lib_change(graph, selections, "cosmos-render")
            continue

        if path.startswith("assets/i18n/"):
            _propagate_lib_change(graph, selections, root_pkg)
            continue

        if path == "assets/triangle_test.gltf":
            selections[root_pkg].bins.add(root_pkg)
            continue

        if path in {
            "assets/scripts/benchmark_processor.py",
            "assets/scripts/benchmark_processor.wat",
        }:
            selections[root_pkg].benches.add("script_runtime")
            continue

        if path.startswith("assets/scripts/"):
            _propagate_lib_change(graph, selections, root_pkg)
            continue

        if path in TOML_ASSET_CONSUMERS:
            lib_pkgs, test_only_pkgs = TOML_ASSET_CONSUMERS[path]
            for lib_pkg in lib_pkgs:
                _propagate_lib_change(graph, selections, lib_pkg)
            for test_pkg in test_only_pkgs:
                selections[test_pkg].lib_unit_tests = True
            if path == "assets/materials.toml":
                selections["cosmos-render"].integration_tests.update(
                    ("gpu_atmo_water", "gpu_pbr_sss")
                )
            continue

        # 4. Fail-closed fallback on unknown paths.
        full_workspace = True
        needs_fmt = True
        unmapped_files.append(path)

    if full_workspace:
        for name in selections:
            selections[name].mark_all(lib_changed=True)

    # Assemble minimal, non-overlapping Clippy, Nextest, doc-test, and
    # determinism command lists within the per-job PR CI budgets.
    ordered_pkgs = sorted(graph.packages)
    root_pkg = graph.root_package
    whole_pkgs = [p for p in ordered_pkgs if selections[p].all_targets]
    partial_pkgs = [
        p
        for p in ordered_pkgs
        if not selections[p].all_targets and selections[p].has_any_compile_target()
    ]
    affected_packages = [
        p for p in ordered_pkgs if selections[p].has_any_compile_target()
    ]

    clippy_cmds: list[list[str]] = []
    if full_workspace:
        clippy_cmds.append(
            ["cargo", "clippy", "--workspace", "--all-targets", "--", *STRICT_CLIPPY_ARGS]
        )
    else:
        if whole_pkgs:
            pkg_flags = [arg for p in whole_pkgs for arg in ("-p", p)]
            clippy_cmds.append(
                ["cargo", "clippy", *pkg_flags, "--all-targets", "--", *STRICT_CLIPPY_ARGS]
            )
        for pkg_name in partial_pkgs:
            sel = selections[pkg_name]
            target_flags = _build_clippy_target_flags(sel, graph.packages[pkg_name])
            if target_flags:
                clippy_cmds.append(
                    ["cargo", "clippy", "-p", pkg_name, *target_flags, "--", *STRICT_CLIPPY_ARGS]
                )

    # Keep PR CI within budget by running affected member crates
    # (`test-crates`) and root client targets (`test-client`) in parallel, and
    # enumerating root `--bins` + explicit `--test <name>` targets rather than
    # `--tests` (which in Cargo includes `cosmos --lib`). Heavy `cosmos --lib`
    # unit tests execute in `.github/workflows/nightly.yml` while `cosmos --lib`
    # still compiles and passes Clippy, doc-tests, and integration tests on PRs.
    def member_commands(packages: set[str]) -> list[list[str]]:
        commands: list[list[str]] = []
        flags = [arg for p in whole_pkgs if p in packages for arg in ("-p", p)]
        if flags:
            commands.append(["cargo", "nextest", "run", *flags, "--no-tests", "warn"])
        for name in partial_pkgs:
            if name in packages:
                targets = _build_nextest_target_flags(selections[name], graph.packages[name])
                if targets:
                    commands.append(
                        ["cargo", "nextest", "run", "-p", name, *targets, "--no-tests", "warn"]
                    )
        return commands

    members = {
        p for p in affected_packages if p != root_pkg and selections[p].has_any_test_target()
    }

    client_nextest_cmds: list[list[str]] = []
    client_involved_pkgs: set[str] = set()
    root_sel = selections[root_pkg]
    if root_sel.all_targets or root_sel.has_any_test_target(defer_lib_unit_tests=True):
        target_flags = _build_nextest_target_flags(
            root_sel,
            graph.packages[root_pkg],
            defer_lib_unit_tests=True,
        )
        if target_flags:
            client_nextest_cmds.append(
                ["cargo", "nextest", "run", "-p", root_pkg, *target_flags, "--no-tests", "warn"]
            )
            client_involved_pkgs.add(root_pkg)

    client_doctest_cmd: list[str] | None = None
    if root_sel.lib_changed and graph.packages[root_pkg].doctest_enabled:
        client_doctest_cmd = ["cargo", "test", "--doc", "-p", root_pkg]
        client_involved_pkgs.add(root_pkg)

    crates_determinism_cmds: list[list[str]] = []
    planet_sel = selections.get("cosmos-planet")
    if planet_sel and (planet_sel.all_targets or planet_sel.lib_changed or planet_sel.lib_unit_tests):
        crates_determinism_cmds.append(
            [
                "cargo",
                "nextest",
                "run",
                "-p",
                "cosmos-planet",
                "--lib",
                "-E",
                "test(/deterministic/)",
                "--no-tests",
                "fail",
            ]
        )

    client_determinism_cmds: list[list[str]] = []
    if (
        root_sel.all_targets
        or root_sel.all_integration_tests
        or "test_harness_foundations" in root_sel.integration_tests
    ):
        client_determinism_cmds.append(
            [
                "cargo",
                "nextest",
                "run",
                "-p",
                root_pkg,
                "--test",
                "test_harness_foundations",
                "-E",
                "test(/deterministic/)",
                "--no-tests",
                "fail",
            ]
        )
        client_involved_pkgs.add(root_pkg)

    def any_transitively_touches(pkgs: Iterable[str], targets: set[str]) -> bool:
        return any(bool(graph.all_deps_closure[p] & targets) for p in pkgs)

    native_audio_input_targets = {"cosmos-audio", root_pkg}
    gpu_targets = {"cosmos-render", "cosmos-test-harness", root_pkg}

    run_lint = bool(clippy_cmds)
    run_test_client = bool(client_nextest_cmds or client_doctest_cmd or client_determinism_cmds)

    # Lavapipe dominates the renderer suite. Count partitions distribute each
    # binary round-robin across four runners, while keeping
    # the server and scripting dependencies out of those builds.
    render = selections["cosmos-render"]
    split_render = (
        render.all_targets
        or render.all_integration_tests
        or "gpu_atmo_water" in render.integration_tests
        or len(render.integration_tests) > 1
    )
    graphics = members & gpu_targets if split_render else set()
    other = members - graphics
    crates_shards = []
    for label, packages, count in (
        ("crates", other, 2 if len(other) >= 4 else 1),
        ("render", graphics, 4),
    ):
        commands = member_commands(packages)
        if not commands:
            continue
        # Match Cargo's feature set to the build that already ran on
        # this runner. Combining renderer and server docs rebuilt both.
        docs = [
            arg
            for p in sorted(packages)
            if selections[p].lib_changed and graph.packages[p].doctest_enabled
            for arg in ("-p", p)
        ]
        for index in range(1, count + 1):
            flags = ["--partition", f"count:{index}/{count}"] if count > 1 else []
            crates_shards.append({
                "label": f"{label} ({index}/{count})",
                "commands": [cmd + flags for cmd in commands],
                "doctest": ["cargo", "test", "--doc", *docs] if docs and index == 1 else None,
                "needs_alsa_udev": any_transitively_touches(packages, native_audio_input_targets),
                "needs_vulkan": any_transitively_touches(packages, gpu_targets),
            })
    if members and not crates_shards:
        raise ValueError("member checks selected without a test target")

    # Keep the eight render_present cases spread across runners even for
    # a focused shader edit. Hash partitioning placed four on one runner.
    render_client = (
        root_sel.all_targets
        or root_sel.all_integration_tests
        or "render_present" in root_sel.integration_tests
    )
    client_shard_count = 4 if (run_test_client and render_client) else 1
    client_shards = list(range(1, client_shard_count + 1))

    return {
        "full_workspace": full_workspace,
        "changed_files": normalized_files,
        "unmapped_files": unmapped_files,
        "affected_packages": affected_packages,
        "run_fmt": needs_fmt,
        "run_lint": run_lint,
        "run_test_crates": bool(crates_shards),
        "run_test_client": run_test_client,
        "crates_shards": crates_shards,
        "client_shard_count": client_shard_count,
        "client_shards": client_shards,
        "lint_needs_alsa_udev": run_lint
        and any_transitively_touches(affected_packages, native_audio_input_targets),
        "client_needs_alsa_udev": run_test_client
        and any_transitively_touches(client_involved_pkgs, native_audio_input_targets),
        "client_needs_vulkan": run_test_client
        and any_transitively_touches(client_involved_pkgs, gpu_targets),
        "clippy_cmds": clippy_cmds,
        "crates_determinism_cmds": crates_determinism_cmds,
        "client_nextest_cmds": client_nextest_cmds,
        "client_doctest_cmd": client_doctest_cmd,
        "client_determinism_cmds": client_determinism_cmds,
    }


def _build_clippy_target_flags(sel: TargetSelection, pkg: PackageInfo) -> list[str]:
    flags: list[str] = []
    if sel.lib_unit_tests and pkg.has_lib:
        flags.append("--lib")
    for bin_name in sorted(sel.bins):
        flags.extend(["--bin", bin_name])
    if sel.all_integration_tests:
        flags.append("--tests")
    else:
        for test_name in sorted(sel.integration_tests):
            flags.extend(["--test", test_name])
    if sel.all_benches:
        flags.append("--benches")
    else:
        for bench_name in sorted(sel.benches):
            flags.extend(["--bench", bench_name])
    if (sel.lib_unit_tests or sel.bins) and "--tests" not in flags:
        flags.extend(["--profile", "test"])
    return flags


def _build_nextest_target_flags(
    sel: TargetSelection,
    pkg: PackageInfo,
    *,
    defer_lib_unit_tests: bool = False,
) -> list[str]:
    if sel.all_targets and defer_lib_unit_tests:
        flags: list[str] = []
        if pkg.bin_names:
            flags.append("--bins")
        for test_name in pkg.test_names:
            flags.extend(["--test", test_name])
        return flags

    flags = []
    if not defer_lib_unit_tests and sel.lib_unit_tests and pkg.has_lib:
        flags.append("--lib")
    for bin_name in sorted(sel.bins):
        flags.extend(["--bin", bin_name])
    if sel.all_integration_tests:
        if defer_lib_unit_tests:
            for test_name in pkg.test_names:
                flags.extend(["--test", test_name])
        else:
            flags.append("--tests")
    else:
        for test_name in sorted(sel.integration_tests):
            flags.extend(["--test", test_name])
    return flags


def _git_changed_files(
    repo_root: Path,
    base: str,
    head: str,
    *,
    diff_mode: str = "merge-base",
) -> tuple[list[str], bool]:
    zero_sha = "0" * 40
    if not base or base == zero_sha:
        return [], True
    candidates = (
        ([base, head],)
        if diff_mode == "tree"
        else ([f"{base}...{head}"], [f"{base}..{head}"])
    )
    for diff_args in candidates:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--name-only", "-z", *diff_args],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            raw = proc.stdout.decode("utf-8", errors="surrogateescape")
            return [p for p in raw.split("\0") if p], False
    return [], True


def _write_github_output(output_path: Path, plan: dict[str, object]) -> None:
    bool_keys = (
        "full_workspace",
        "run_fmt",
        "run_lint",
        "run_test_crates",
        "run_test_client",
        "lint_needs_alsa_udev",
        "client_needs_alsa_udev",
        "client_needs_vulkan",
    )
    json_keys = (
        "affected_packages",
        "crates_shards",
        "client_shard_count",
        "client_shards",
        "clippy_cmds",
        "crates_determinism_cmds",
        "client_nextest_cmds",
        "client_doctest_cmd",
        "client_determinism_cmds",
    )
    lines: list[str] = []
    for key in bool_keys:
        lines.append(f"{key}={'true' if plan[key] else 'false'}")
    for key in json_keys:
        lines.append(f"{key}={json.dumps(plan[key], separators=(',', ':'))}")
    with output_path.open("a", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def _write_github_summary(summary_path: Path, plan: dict[str, object]) -> None:
    pkgs = ", ".join(f"`{p}`" for p in plan["affected_packages"]) or "_none (docs/non-CI only)_"
    mode = "full workspace" if plan["full_workspace"] else "incremental affected scope"
    lines = [
        "### Affected CI Scope",
        "",
        f"- **Mode**: {mode}",
        f"- **Changed files**: {len(plan['changed_files'])}",
        f"- **Affected packages ({len(plan['affected_packages'])})**: {pkgs}",
        f"- **Jobs**: fmt=`{plan['run_fmt']}`, lint=`{plan['run_lint']}`, "
        f"test-crates=`{plan['run_test_crates']}`, test-client=`{plan['run_test_client']}`",
    ]
    if plan["unmapped_files"]:
        unmapped = ", ".join(f"`{p}`" for p in plan["unmapped_files"])
        lines.append(f"- **Unmapped paths (triggered full-workspace fallback)**: {unmapped}")
    with summary_path.open("a", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--base", type=str, default="")
    parser.add_argument("--head", type=str, default="HEAD")
    parser.add_argument(
        "--diff-mode",
        choices=("merge-base", "tree"),
        default="merge-base",
        help="Use 'tree' when HEAD is already a synthetic merge commit or pushed SHA.",
    )
    parser.add_argument("--changed-files-stdin", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--github-output", type=Path, default=None)
    parser.add_argument("--github-summary", type=Path, default=None)
    args = parser.parse_args(argv)

    graph = load_workspace_graph(args.repo_root)
    force_all = args.all
    changed_files: list[str] = []
    if args.changed_files_stdin:
        changed_files = [line.rstrip("\r\n") for line in sys.stdin]
    elif not force_all:
        changed_files, fallback_all = _git_changed_files(
            args.repo_root,
            args.base,
            args.head,
            diff_mode=args.diff_mode,
        )
        force_all = force_all or fallback_all

    plan = compute_affected_scope(graph, changed_files, force_all=force_all)
    if args.github_output is not None:
        _write_github_output(args.github_output, plan)
    if args.github_summary is not None:
        _write_github_summary(args.github_summary, plan)

    json.dump(plan, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
