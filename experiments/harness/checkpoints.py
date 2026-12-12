"""Start-up identity check of predictor checkpoints.

Weights are not in git.  ``experiments/config/checkpoints.toml`` records, per backend ("ours" / "released"), every file's
path (relative to the checkpoint directory) and SHA256.  ``verify`` recomputes the hashes and raises
``CheckpointMismatchError`` if any file is missing or differs, so a result can never silently come from other weights.

The check is deliberately dumb: no tolerance, no "close enough", no cache of earlier results (a cache keyed on size/mtime
would accept a replaced file of the same size).  It runs once per (backend, directory) per process.

``verify_or_exit`` is the command-line form: print every problem, exit status 2.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tomllib
from pathlib import Path
from typing import Dict, List, Optional

SPEC_PATH = Path(__file__).resolve().parents[1] / "config" / "checkpoints.toml"
BACKENDS = ("ours", "released")

_VERIFIED: set = set()


class CheckpointMismatchError(RuntimeError):
    """A checkpoint file is missing or its SHA256 differs from experiments/config/checkpoints.toml."""


class MissingCheckpointDir(CheckpointMismatchError):
    """No checkpoint directory was named: neither an explicit argument nor the backend's dir_env.

    A subclass of ``CheckpointMismatchError`` so that every existing handler (``verify_or_exit``
    and the proxy's call sites) already treats it as a hard stop rather than a warning.
    """


def load_spec(path: Optional[Path | str] = None) -> Dict[str, dict]:
    p = Path(path or SPEC_PATH)
    spec = tomllib.loads(p.read_text())
    for b in BACKENDS:
        if b not in spec or "sha256" not in spec[b] or not spec[b]["sha256"]:
            raise CheckpointMismatchError(f"{p}: backend {b!r} has no sha256 table")
    return spec


def resolve_dir(backend: str, directory: Optional[str | Path] = None, spec: Optional[dict] = None) -> Path:
    """Explicit argument, else the backend's environment variable.  Nothing else; no auto-detect.

    With neither, this raises ``MissingCheckpointDir``.  The ordered ``default_dir`` candidates in
    ``checkpoints.toml`` are no longer selected automatically -- they are known locations quoted in
    that error so the operator can set the variable -- because which weights produced a number must
    be a statement someone made, not a property of which machine happened to run it.

    The environment variable is taken as given, existing or not: it is the operator's explicit
    statement and must not be second-guessed, or a typo would silently pick another machine's
    weights.  A directory that exists but holds different weights is still caught by ``verify``.
    """
    spec = spec or load_spec()
    if directory:
        return Path(directory)
    entry = spec[backend]
    env = os.environ.get(entry["dir_env"])
    if env:
        return Path(env)
    default = entry["default_dir"]
    candidates = [default] if isinstance(default, str) else [str(c) for c in default]
    known = "\n  ".join(f"{c}{'' if Path(c).is_dir() else '   (not on this machine)'}" for c in candidates)
    raise MissingCheckpointDir(
        f"no checkpoint directory for backend {backend!r}: pass it explicitly or set {entry['dir_env']}.\n"
        "There is no auto-detect: a run must state which weights it used.\n"
        f"Known locations:\n  {known or '(none recorded)'}"
    )


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify(backend: str, directory: Optional[str | Path] = None, spec_path: Optional[Path | str] = None,
           *, force: bool = False) -> Dict[str, str]:
    """Check every recorded file of ``backend`` under ``directory``.  Returns {relative path: sha256} on success."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    spec = load_spec(spec_path)
    root = resolve_dir(backend, directory, spec)
    key = (backend, str(root.resolve()) if root.exists() else str(root), str(spec_path or SPEC_PATH))
    expected: Dict[str, str] = spec[backend]["sha256"]
    if key in _VERIFIED and not force:
        return dict(expected)
    problems: List[str] = []
    for rel, want in expected.items():
        f = root / rel
        if not f.is_file():
            problems.append(f"missing  {f}")
            continue
        got = sha256_file(f)
        if got != want:
            problems.append(f"mismatch {f}\n           expected {want}\n           actual   {got}")
    if problems:
        raise CheckpointMismatchError(
            f"checkpoint check FAILED for backend {backend!r} in {root}  ({len(problems)} of {len(expected)} files):\n  "
            + "\n  ".join(problems)
            + "\nResults from other weights are not comparable; do not edit checkpoints.toml to make this pass.")
    _VERIFIED.add(key)
    return dict(expected)


def verify_or_exit(backend: str, directory: Optional[str | Path] = None, spec_path: Optional[Path | str] = None) -> None:
    try:
        verify(backend, directory, spec_path)
    except CheckpointMismatchError as e:
        print(e, file=sys.stderr)
        sys.exit(2)
