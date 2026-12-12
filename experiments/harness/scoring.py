"""Single source of truth for the composite score S, thresholds and feasibility.

Nothing else in the repository may re-implement S, inline the formula, or
rescale it.  If this definition is wrong, change it HERE and record why in
AUDIT.md.

Definition (AUDIT.md section 3, ruling 2026-11-06)
--------------------------------------------------
S = p_sol + p_nf + (1 - p_hem)        (a SUM, range [0, 3]; Eq. 1 of the paper)

Figure 2 of the submitted manuscript plotted the MEAN (S/3, script
``make_peptide_refinement_figure_v6.py``: "Total = mean(Sol, NF, 1-Hem)") while
labelling it S.  That scale survives only as ``composite_score_legacy`` for
reproducing the old figure.

Hemolysis scale (AUDIT.md section 9, decision 2026-11-09: option A)
-------------------------------------------------------------------
``p_hem`` is on the scale named by ``HEMOLYSIS_SCALE`` (config).  Canonical =
CALIBRATED, ``predictors.calibrate_hemolysis`` (raw 0.55 -> 0.5); all manuscript
numbers were obtained on it.  The classifier threshold 0.5 on that scale is raw
0.55; the manuscript never disclosed that.

Thresholds and scale (config, T13)
----------------------------------
The canonical hemolysis scale and the pass thresholds are NOT defined here any
more: they are read from ``experiments/config/harness.toml`` via
``experiments.harness.config``.  Module attributes (``SOL_MIN`` ...) are loaded
from there at import time.  Both scales stay selectable (``"calibrated"``,
``"raw"``); every manifest records which one a run used.

Classifier pass thresholds (hemolysis lower is better, inclusive as in the
manuscript, ``p_hem <= hem_max``).  The aggressive-refinement script used a
strict ``< 0.5``; this is irrelevant unless a value equals 0.5 exactly.

Changing any threshold definition needs PI sign-off (EXPERIMENTS.md section 6).
"""
from __future__ import annotations

from typing import Dict, List, Mapping

from .config import load_config

CONFIG = load_config()

SOL_MIN = CONFIG.scoring.sol_min
NF_MIN = CONFIG.scoring.nf_min
HEM_MAX = CONFIG.scoring.hem_max

# Stricter "design gate" used ONLY by post-hoc analysis scripts in the paper
# workspace.  No agent ever used it.  NOT used by ``is_feasible``.
DESIGN_SOL_MIN = CONFIG.scoring.design_sol_min
DESIGN_NF_MIN = CONFIG.scoring.design_nf_min
DESIGN_HEM_MAX = CONFIG.scoring.design_hem_max

HEMOLYSIS_SCALE = CONFIG.scoring.hemolysis_scale
PREDICTOR = CONFIG.scoring.predictor


def hemolysis_to_scale(raw: float, scale: str = HEMOLYSIS_SCALE) -> float:
    """Raw hemolysis sigmoid -> the configured scale (``scale`` defaults to the config's)."""
    if scale in ("raw", "prob"):   # "prob": released predictor, the value already is the model's p
        return float(raw)
    if scale == "calibrated":
        from .predictors import calibrate_hemolysis  # single implementation of the map
        return calibrate_hemolysis(float(raw))
    raise ValueError(f"unknown hemolysis scale {scale!r}")


def composite_score(p_sol: float, p_nf: float, p_hem: float) -> float:
    """S = p_sol + p_nf + (1 - p_hem).  ``p_hem`` on the calibrated scale."""
    return float(p_sol) + float(p_nf) + (1.0 - float(p_hem))


def composite_score_legacy(p_sol: float, p_nf: float, p_hem: float) -> float:
    """DEPRECATED.  S/3 as plotted in Figure 2 of the submitted manuscript.

    Only for reproducing the old figure.  Never use it for new results.
    """
    return composite_score(p_sol, p_nf, p_hem) / 3.0


def failing_properties(p_sol: float, p_nf: float, p_hem: float) -> List[str]:
    failed = []
    if not p_sol >= SOL_MIN:
        failed.append("solubility")
    if not p_nf >= NF_MIN:
        failed.append("nonfouling")
    if not p_hem <= HEM_MAX:
        failed.append("hemolysis")
    return failed


def is_feasible(p_sol: float, p_nf: float, p_hem: float) -> bool:
    return not failing_properties(p_sol, p_nf, p_hem)


def score_record(scores: Mapping[str, float]) -> Dict[str, float]:
    """Return ``scores`` (keys solubility/nonfouling/hemolysis) plus ``S``."""
    out = {k: float(scores[k]) for k in ("solubility", "nonfouling", "hemolysis")}
    out["S"] = composite_score(out["solubility"], out["nonfouling"], out["hemolysis"])
    return out
