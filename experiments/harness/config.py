"""Loader for the harness config (the single source of scale / thresholds / termination).

WHICH config file is never implicit.  A caller either passes ``path``, or sets
``AGENTP_HARNESS_CONFIG``; with neither, ``load_config`` raises ``MissingHarnessConfig``.
There is NO fallback to ``harness.toml``.

Why (the failure this prevents): ``harness.toml`` carries ``predictor = "ours"`` and the
calibrated hemolysis scale, ``harness_released.toml`` carries ``predictor = "released"`` and
``prob``.  ``scoring.CONFIG`` and ``predictors._CFG`` are read ONCE at import from the
process-wide variable, so a released-predictor run launched without it scored every sequence
with the self-trained model on calibrated thresholds while its manifest recorded whichever
config the runner named.  The numbers and the manifest disagreed and nothing downstream could
tell.  ``optimizers/agent.assert_harness_config_active`` catches that for agent runs only; the
raise here closes the same hole for every other entry point (scripts, server.py, new runners).

Consequence, by design: importing ``experiments.harness.scoring`` or ``.predictors`` without
``AGENTP_HARNESS_CONFIG`` now fails immediately instead of quietly selecting "ours".  Run
scripts and the test suite with the variable set, e.g.
    AGENTP_HARNESS_CONFIG=experiments/config/harness_released.toml

Environment (explicit, recorded in every manifest):
    AGENTP_HARNESS_CONFIG    path to the config file; REQUIRED unless ``path`` is passed
    AGENTP_HEMOLYSIS_SCALE   "calibrated" | "raw"  (for the sensitivity analysis)

``HarnessConfig.manifest_dict()`` is what goes into ``manifest.json``; the field
``hemolysis_scale`` must be present for a run to count.
"""
from __future__ import annotations

import hashlib
import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

# The self-trained ("ours") config.  NOT a fallback: it is named here so that callers and error
# messages can refer to it, and so tests that mean "the harness.toml contents" say so explicitly.
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "harness.toml"
CONFIG_DIR = DEFAULT_PATH.parent
CONFIG_ENV = "AGENTP_HARNESS_CONFIG"
SCALES = ("calibrated", "raw", "prob")
PREDICTORS = ("ours", "released")
CONDITIONS = ("conservative", "aggressive")


class MissingHarnessConfig(RuntimeError):
    """No harness config was named: neither the ``path`` argument nor ``AGENTP_HARNESS_CONFIG``."""


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def calibrate_with(cal: "Calibration", raw: float) -> float:
    """The ONE implementation of the hemolysis calibration map (predictors.calibrate_hemolysis calls it)."""
    if raw <= cal.hem_raw_mid:
        c = (raw - cal.hem_raw_lo) / (cal.hem_raw_mid - cal.hem_raw_lo) * 0.5
    else:
        c = 0.5 + (raw - cal.hem_raw_mid) / (cal.hem_raw_hi - cal.hem_raw_mid) * 0.5
    return max(0.0, min(1.0, c))


@dataclass(frozen=True)
class Scoring:
    """Thresholds are written in p units (the model's own output; harness raw = sigmoid(p)) and the
    harness-unit values are DERIVED from them.  Legacy configs (``sol_min``/``nf_min``/``hem_max`` already in
    harness units) are still read, ``threshold_unit == "legacy"``, so archived configs stay reproducible."""
    hemolysis_scale: str
    sol_min_p: float
    nf_min_p: float
    hem_max_p: float
    hem_max_raw_scale: float   # hem threshold on the RAW scale (sensitivity analysis only; AUDIT 12: raw 0.5 -> 0/300 feasible)
    sol_min: float             # derived, harness units (raw sigmoid)
    nf_min: float              # derived, harness units (raw sigmoid)
    hem_max: float             # derived, harness units of the configured scale
    threshold_unit: str        # "p" | "legacy"
    predictor: str             # "ours" (self-trained, harness raw = sigmoid(p)) | "released" (author-released, harness value = p)
    design_sol_min: float
    design_nf_min: float
    design_hem_max: float


@dataclass(frozen=True)
class Calibration:
    hem_raw_lo: float
    hem_raw_mid: float
    hem_raw_hi: float


@dataclass(frozen=True)
class Termination:
    max_rounds_conservative: int
    max_rounds_aggressive: int
    revisit_limit: int
    no_progress_patience: int

    def max_rounds(self, condition: str) -> int:
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")
        return self.max_rounds_conservative if condition == "conservative" else self.max_rounds_aggressive


@dataclass(frozen=True)
class HarnessConfig:
    scoring: Scoring
    termination: Termination
    calibration: Calibration
    path: str
    file_sha256: str
    scale_source: str  # "config" | "env:AGENTP_HEMOLYSIS_SCALE"

    def manifest_dict(self) -> Dict[str, Any]:
        s, t = self.scoring, self.termination
        return {
            "hemolysis_scale": s.hemolysis_scale,
            "hemolysis_scale_source": self.scale_source,
            "thresholds": {"sol_min": s.sol_min, "nf_min": s.nf_min, "hem_max": s.hem_max},
            "thresholds_p": {"sol_min_p": s.sol_min_p, "nf_min_p": s.nf_min_p, "hem_max_p": s.hem_max_p,
                             "hem_max_raw_scale": s.hem_max_raw_scale},
            "threshold_unit": s.threshold_unit,
            "predictor": s.predictor,
            "calibration": {"hem_raw_lo": self.calibration.hem_raw_lo, "hem_raw_mid": self.calibration.hem_raw_mid,
                            "hem_raw_hi": self.calibration.hem_raw_hi},
            "termination": {
                "max_rounds_conservative": t.max_rounds_conservative,
                "max_rounds_aggressive": t.max_rounds_aggressive,
                "revisit_limit": t.revisit_limit,
                "no_progress_patience": t.no_progress_patience,
            },
            "harness_config_path": self.path,
            "harness_config_sha256": self.file_sha256,
        }


def _req(d: Dict[str, Any], key: str, typ):
    if key not in d:
        raise KeyError(f"harness config is missing required key {key!r}")
    v = d[key]
    if typ is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"{key} must be a number, got {v!r}")
        return float(v)
    if isinstance(v, bool) or not isinstance(v, typ):
        raise TypeError(f"{key} must be {typ.__name__}, got {v!r}")
    return v


def load_config(path: Optional[str | os.PathLike] = None, env: Optional[Dict[str, str]] = None) -> HarnessConfig:
    env = os.environ if env is None else env
    named = path or env.get(CONFIG_ENV)
    if not named:
        available = sorted(q.name for q in CONFIG_DIR.glob("harness*.toml"))
        raise MissingHarnessConfig(
            f"no harness config named: pass `path` or set {CONFIG_ENV}.\n"
            "There is no fallback: the predictor and the thresholds would otherwise be chosen "
            f"silently from {DEFAULT_PATH.name} (predictor 'ours', calibrated scale) while the "
            "manifest recorded whatever the runner named.\n"
            f"Available in {CONFIG_DIR}: {', '.join(available) or '(none)'}\n"
            f"    {CONFIG_ENV}=experiments/config/harness_released.toml   # the pre-registered released predictor"
        )
    p = Path(named)
    raw_bytes = p.read_bytes()
    d = tomllib.loads(raw_bytes.decode())
    sc, tm, cb = d.get("scoring", {}), d.get("termination", {}), d.get("calibration", {})
    pr = d.get("predictor", {})
    predictor = pr.get("name", "ours")
    if predictor not in PREDICTORS:
        raise ValueError(f"predictor.name must be one of {PREDICTORS}, got {predictor!r}")
    scale, source = _req(sc, "hemolysis_scale", str), "config"
    override = env.get("AGENTP_HEMOLYSIS_SCALE")
    if override:
        scale, source = override.strip().lower(), "env:AGENTP_HEMOLYSIS_SCALE"
    if scale not in SCALES:
        raise ValueError(f"hemolysis_scale must be one of {SCALES}, got {scale!r}")
    if predictor == "released" and scale != "prob":
        raise ValueError("predictor 'released' reports the model's own p: hemolysis_scale must be 'prob'")
    if predictor == "ours" and scale == "prob":
        raise ValueError("hemolysis_scale 'prob' is only defined for predictor 'released'")
    calib = Calibration(_req(cb, "hem_raw_lo", float), _req(cb, "hem_raw_mid", float), _req(cb, "hem_raw_hi", float))
    if not (0.0 <= calib.hem_raw_lo < calib.hem_raw_mid < calib.hem_raw_hi <= 1.0):
        raise ValueError(f"calibration must satisfy 0 <= lo < mid < hi <= 1, got {calib}")
    has_p = any(k in sc for k in ("sol_min_p", "nf_min_p", "hem_max_p"))
    has_legacy = any(k in sc for k in ("sol_min", "nf_min", "hem_max"))
    if has_p and has_legacy:
        raise ValueError("config mixes p-unit thresholds (*_p) with legacy harness-unit thresholds; use one")
    if has_p:
        sol_p, nf_p, hem_p = _req(sc, "sol_min_p", float), _req(sc, "nf_min_p", float), _req(sc, "hem_max_p", float)
        hem_raw_scale = _req(sc, "hem_max_raw_scale", float)
        # round(.., 12): removes ~1e-16 float noise of sigmoid/logit round-trips so that a value exactly on the
        # manuscript-era boundary (e.g. hem == 0.5, inclusive) is judged as before; far below any model resolution.
        if predictor == "released":   # harness value IS p: thresholds are used as written (no sigmoid, no calibration)
            sol_min, nf_min, hem_max = sol_p, nf_p, hem_p
        else:
            sol_min, nf_min = round(sigmoid(sol_p), 12), round(sigmoid(nf_p), 12)
            hem_max = round(calibrate_with(calib, sigmoid(hem_p)), 12) if scale == "calibrated" else hem_raw_scale
        unit = "p"
    else:  # legacy file: values already in harness units
        sol_min, nf_min, hem_max = _req(sc, "sol_min", float), _req(sc, "nf_min", float), _req(sc, "hem_max", float)
        sol_p = nf_p = hem_p = float("nan"); hem_raw_scale = hem_max
        unit = "legacy"
    scoring = Scoring(scale, sol_p, nf_p, hem_p, hem_raw_scale, sol_min, nf_min, hem_max, unit, predictor,
                      _req(sc, "design_sol_min", float), _req(sc, "design_nf_min", float),
                      _req(sc, "design_hem_max", float))
    term = Termination(_req(tm, "max_rounds_conservative", int), _req(tm, "max_rounds_aggressive", int),
                       _req(tm, "revisit_limit", int), _req(tm, "no_progress_patience", int))
    for name, v in (("max_rounds_conservative", term.max_rounds_conservative),
                    ("max_rounds_aggressive", term.max_rounds_aggressive),
                    ("revisit_limit", term.revisit_limit), ("no_progress_patience", term.no_progress_patience)):
        if v < 1:
            raise ValueError(f"{name} must be >= 1, got {v}")
    return HarnessConfig(scoring, term, calib, str(p), hashlib.sha256(raw_bytes).hexdigest(), source)


def require_scale_in_manifest(manifest: Dict[str, Any]) -> str:
    """A run without the hemolysis scale recorded does not count.  Returns the scale or raises."""
    cfg = manifest.get("config") or {}
    scale = cfg.get("hemolysis_scale") or (manifest.get("extra") or {}).get("hemolysis_scale")
    if scale not in SCALES:
        raise ValueError("manifest has no valid `hemolysis_scale`: result does not count (see AUDIT.md section 15)")
    return scale
