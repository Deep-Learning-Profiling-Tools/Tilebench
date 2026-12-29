"""Provenance of a benchmark run: which source, software stack and device
produced it.

collect() is called once, before any measurement, and returns a JSON-ready
dict. It never raises: a field that cannot be determined (no git, no GPU,
backend not installed) is None, and a source-control failure is described in
source["error"].

Where it is stored (the result JSON formats are unchanged, so every existing
reader keeps working):
  - run_bench.py writes a sidecar with the same file name as the run's timing
    and autotune logs, in its own directory:
        results/<gpu>/logs/provenance/<op>_<mode>_<backends>.json
    (tilebench.paths.provenance_log_path), or next to an explicit --output as
    <output stem>.provenance.json; its "run" block names the logs and the
    summary CSV it describes.
  - run_bench_all.py adds it under the "provenance" key of the run's
    results/<gpu>/runs/<timestamp>/summary.json.
Both callers add a "timing" entry (per operator for run_bench_all.py): the
requested and the effective CUDA-graph mode of the timed region, see
tilebench.core.timer.timing_mode (ROCm runs eagerly even when graphs are
requested).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tilebench import hardware
from tilebench.paths import PACKAGE_ROOT

SCHEMA = "tilebench-provenance/1"

#: Tracked files under these paths are benchmark output, not source: a run that
#: rewrites results/<gpu>/csv/ does not make the next run's source "dirty".
_DATA_PATHS = ("results",)
_MAX_LISTED = 50


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True, timeout=60).stdout


def source_state(repo: Path = PACKAGE_ROOT) -> dict:
    """Commit and working-tree state of the checkout holding ``repo``.

    Paths under results/ are benchmark output and never count.
    tracked_dirty: a tracked file differs from HEAD (staged or not).
    dirty: tracked_dirty, or an untracked (not ignored) file exists, since an
    untracked source file can change what runs just as well."""
    try:
        top = Path(_git(repo, "rev-parse", "--show-toplevel").strip())
        sha = _git(top, "rev-parse", "HEAD").strip()
        # Filtered here rather than with an exclude pathspec, which older Git
        # (2.27) does not apply to untracked files.
        status = [(line[:2], line[3:]) for line in _git(
            top, "status", "--porcelain", "--untracked-files=all").splitlines()
            if not line[3:].startswith(tuple(f"{p}/" for p in _DATA_PATHS))]
        changed = [path for code, path in status if code != "??"]
        untracked = [path for code, path in status if code == "??"]
    except Exception as e:  # no git, not a checkout, ...
        return {"git_sha": None, "dirty": None, "tracked_dirty": None,
                "error": f"{type(e).__name__}: {e}".strip()}
    return {"git_sha": sha, "dirty": bool(changed or untracked), "tracked_dirty": bool(changed),
            "dirty_files": changed[:_MAX_LISTED], "untracked_files": untracked[:_MAX_LISTED]}


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_version(module: str) -> str | None:
    """Version of whichever distribution provides ``module`` (Triton ships as
    ``triton`` on CUDA and under another distribution name on ROCm), falling
    back to the distribution named like the module when the installed
    metadata does not map it (tilelang 0.1.11)."""
    try:
        dists = importlib.metadata.packages_distributions().get(module, [])
    except Exception:
        dists = []
    for dist in [*dists, module]:
        version = _distribution_version(dist)
        if version:
            return version
    return None


#: Patches of an installed distribution kept in the repository: patches/tilelang-*.patch
#: (applied in site-packages with `patch -p1`).
PATCH_DIR = PACKAGE_ROOT.parent / "patches"


def _patch_hunks(text: str) -> dict[str, list[tuple[str, str]]]:
    """{target path (after -p1): [(old block, new block), ...]} of a unified diff."""
    files: dict[str, list[tuple[str, str]]] = {}
    target, lines, i = None, text.splitlines(), 0
    while i < len(lines):
        header = re.match(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", lines[i])
        if lines[i].startswith("+++ "):
            target = lines[i][4:].split("\t")[0].split("/", 1)[1]
        elif header and target:
            n_old, n_new = (int(g) if g is not None else 1 for g in header.groups())
            old, new = [], []
            while len(old) < n_old or len(new) < n_new:
                i += 1
                mark, body = lines[i][:1], lines[i][1:]
                if mark in ("-", " ", ""):
                    old.append(body)
                if mark in ("+", " ", ""):
                    new.append(body)
            files.setdefault(target, []).append(("\n".join(old), "\n".join(new)))
        i += 1
    return files


def tilelang_patches(patch_dir: Path = PATCH_DIR, site_packages: Path | None = None) -> list[dict] | None:
    """The repository's TileLang patches and whether the installed package contains them.

    `applied` is read from the installed files, not assumed: True when the new side of every hunk is
    present, False when every old side is, None for anything else (partially applied, other version).
    None when TileLang is not installed; [] when the repository has no patch for the installed version."""
    try:
        if site_packages is None:
            spec = importlib.util.find_spec("tilelang")
            if spec is None or not spec.origin:
                return None
            site_packages = Path(spec.origin).resolve().parents[1]
        version, out = _module_version("tilelang"), []
        for patch in sorted(Path(patch_dir).glob(f"tilelang-{version}-*.patch")):
            raw = patch.read_bytes()
            new_side, old_side, files = [], [], {}
            for target, hunks in _patch_hunks(raw.decode()).items():
                path = Path(site_packages) / target
                data = path.read_bytes() if path.exists() else b""
                text = "\n".join(data.decode().splitlines())
                files[target] = hashlib.sha256(data).hexdigest()
                new_side += [new in text for _, new in hunks]
                old_side += [old in text for old, _ in hunks]
            applied = True if new_side and all(new_side) else False if old_side and all(old_side) else None
            out.append({"patch": patch.name, "patch_sha256": hashlib.sha256(raw).hexdigest(),
                        "applied": applied, "installed_files_sha256": files})
        return out
    except Exception as e:
        return [{"patch": None, "applied": None, "error": f"{type(e).__name__}: {e}"}]


def software_state() -> dict:
    state = {"python": platform.python_version(), "torch": None, "torch_cuda": None,
             "torch_hip": None}
    try:
        import torch
        state.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                     torch_hip=torch.version.hip)
    except Exception:
        pass
    state["triton"] = _module_version("triton")
    state["tilelang"] = _module_version("tilelang")
    state["tilelang_patches"] = tilelang_patches()
    # cuda.tile is a namespace package shared with other cuda-* distributions,
    # so it is looked up by distribution name.
    state["cuda_tile"] = _distribution_version("cuda-tile")
    return state


def device_state(requested_label: str) -> dict:
    dev = hardware.device_info()
    return {
        "requested_label": requested_label,
        "name": dev.name if dev else None,
        "vendor": dev.vendor if dev else None,
        "arch": hardware.detect_arch(),
        "compute_capability": list(dev.capability) if dev and dev.capability else None,
        "gcn_arch_name": dev.gcn_arch_name if dev else None,
    }


def collect(requested_label: str) -> dict:
    """Provenance of a run whose results go to results/<requested_label>/."""
    return {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source_state(),
        "software": software_state(),
        "device": device_state(requested_label),
        "host": {"hostname": socket.gethostname(), "argv": list(sys.argv)},
    }
