"""Per-run manifest: ``runs/<exp_id>/manifest.json`` (CLAUDE.md constraint 4).

A result without a manifest must not enter the paper.  The seed is mandatory
(constraint 3): there is no default and ``None`` is rejected.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from .budget import Budget


def config_hash(config: Dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


#: Identifies HOW ``git_dirty_hash`` was computed, so a value can never be compared
#: across a change of method without that being visible.  It is not decoration: the
#: manifests written on this machine BEFORE the cp936 fix carry a 64-hex
#: ``git_dirty_hash`` that was computed from the porcelain status ALONE (the diff
#: failed to decode and was swallowed, AUDIT 34.6-2 / 37).  Those values look exactly
#: like content hashes and are NOT comparable with the ones written now.  A manifest
#: with no ``git_dirty_hash_algo`` key is one of those, or predates the field.
DIRTY_HASH_ALGO = "sha256(diff_bytes.strip() + b'\\n' + status_bytes.strip())/v2"


def _git_bytes(args, cwd) -> Optional[bytes]:
    """Raw stdout of a git command, or ``None`` if the command could not be run.

    Bytes, not text.  ``subprocess(text=True)`` decodes with the PROCESS LOCALE,
    which is cp936 on a Chinese Windows install; any byte in the output that is
    not valid in that codepage then raises ``UnicodeDecodeError``.  The previous
    implementation caught that in a bare ``except`` and returned ``None``, so
    ``git_dirty_hash`` silently degraded into a hash of the porcelain status
    alone: a non-null, 64-hex value that LOOKS like a content hash but cannot
    distinguish two different edits to the same set of files (AUDIT 34.6-2).
    """
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                              check=True).stdout
    except Exception:
        return None


def _git(args, cwd) -> Optional[str]:
    """Text output of a git command, decoded as UTF-8 (git's own output encoding).

    ``None`` means the command could not be run.  A decode failure is reported in
    the value itself rather than collapsed into ``None``, so it can never be
    mistaken for "not a git repository".
    """
    out = _git_bytes(args, cwd)
    if out is None:
        return None
    try:
        return out.decode("utf-8").strip()
    except UnicodeDecodeError as e:
        return f"unavailable: git output is not valid UTF-8: {e!r}"


def git_info(repo: Path | str) -> Dict[str, Any]:
    """Git identity of the code that produced a run.

    ``git_dirty_hash`` is either a real content hash of the uncommitted state or
    an explicit ``"unavailable: ..."`` string.  It is never a value that merely
    looks like a hash: an unreadable diff must not silently become a hash of
    whatever else was at hand.  ``None`` is reserved for a CLEAN tree.
    """
    sha = _git(["rev-parse", "HEAD"], repo)
    status = _git_bytes(["status", "--porcelain"], repo)
    dirty = bool(status and status.strip())
    diff_hash = None
    algo = None
    if dirty:
        algo = DIRTY_HASH_ALGO
        # Tracked changes, hashed as RAW BYTES; untracked files appear in the
        # porcelain status by name only.  The byte composition is the same one
        # the pre-fix code produced on a UTF-8 machine, so hashes written there
        # remain comparable with hashes written here.
        try:
            diff = subprocess.run(["git", "diff", "HEAD"], cwd=repo,
                                  capture_output=True, check=True).stdout
        except Exception as e:
            diff_hash = f"unavailable: `git diff HEAD` failed: {e!r}"
        else:
            h = hashlib.sha256()
            h.update(diff.strip())
            h.update(b"\n")
            h.update(status.strip())
            diff_hash = h.hexdigest()
    return {"git_sha": sha, "git_branch": _git(["branch", "--show-current"], repo),
            "git_dirty": dirty, "git_dirty_hash": diff_hash,
            "git_dirty_hash_algo": algo}


def env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch"] = None
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = None
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except Exception:
        pass
    return info


class ManifestExists(FileExistsError):
    """A manifest is already present: writing would destroy the record of a run."""


def unique_run_dir(parent: Path | str, exp_id: str) -> Path:
    """``<parent>/<exp_id>__<UTC timestamp>``, guaranteed not to exist yet.

    For runs that are repeated ad hoc (re-validations, pilots, smoke runs).  A fixed
    directory name means the second run silently overwrites the first one's manifest,
    and a manifest is the only record of what a result was produced by: predictor
    calls, seed, git sha, checkpoint identity.  A warm-cache re-run of T1 overwrote
    the manifest that recorded the original 1716 GPU forwards exactly this way.

    Not applied to the named experiment directories (``t2_es_reproduce``,
    ``aggressive_pool_released_legacy`` ...): AUDIT.md cites those by name, so they
    stay fixed and are protected by ``write_manifest``'s refusal to overwrite instead.
    """
    parent = Path(parent)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cand = parent / f"{exp_id}__{stamp}"
    n = 2
    while cand.exists():            # same second, or a re-run inside one second
        cand = parent / f"{exp_id}__{stamp}-{n}"
        n += 1
    return cand


def write_manifest(
    run_dir: Path | str,
    *,
    exp_id: str,
    config: Dict[str, Any],
    seed: int,
    budget: Budget,
    model_versions: Optional[Dict[str, str]] = None,
    repo: Path | str = ".",
    extra: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> Path:
    """Write ``<run_dir>/manifest.json``.

    Refuses to overwrite an existing manifest (``overwrite=False`` by default): a
    manifest is a record, and re-running into the same directory destroys the only
    evidence of what the earlier result was produced by.  ``overwrite=True`` has to be
    passed deliberately, at the call site, by someone who means it.
    """
    if seed is None or isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an explicit int (constraint 3: no implicit randomness)")
    run_dir = Path(run_dir)
    existing = run_dir / "manifest.json"
    if existing.exists() and not overwrite:
        raise ManifestExists(
            f"{existing} already exists and would be overwritten. A manifest is the only "
            f"record of what produced a result (seed, predictor calls, git sha, checkpoint "
            f"hashes), so it is never replaced implicitly. Use a new exp_id / run directory "
            f"(see unique_run_dir), move the old run aside, or pass overwrite=True."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    m = {
        "exp_id": exp_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "config_hash": config_hash(config),
        "seed": seed,
        "budget": budget.to_dict(),
        "predictor_calls": budget.predictor_calls,
        "cache_hits": budget.cache_hits,
        "llm_calls": budget.llm_calls,
        "llm_prompt_tokens": budget.llm_prompt_tokens,
        "llm_completion_tokens": budget.llm_completion_tokens,
        "llm_cached_tokens": budget.llm_cached_tokens,
        "wall_clock_s": round(budget.wall_clock_s, 3),
        "model_versions": model_versions,
        **git_info(repo),
        "env": env_info(),
    }
    if extra:
        m["extra"] = extra
    path = run_dir / "manifest.json"
    path.write_text(json.dumps(m, indent=2, default=str))
    return path
