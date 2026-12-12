"""Main and SI mechanism figures from a committed counterfactual summary.

Random positions exclude sites already containing the chosen residue. The main
panel weights all 73 starts equally; the SI panel pools valid candidates. Bars
show each run, without recomputing averages or calling a model.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "font.size": 8, "axes.spines.right": False, "axes.spines.top": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
BLUE, ORANGE, GREY, PURPLE = "#357B9C", "#D07949", "#AAB4BC", "#795C8C"
META = {"Creator": "Matplotlib", "CreationDate": dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc),
        "ModDate": dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)}


def bars(ax, data, ordered, basis):
    for group, key in enumerate(("site_random_residue", "residue_valid_substitutions_only")):
        for i, r in enumerate(ordered):
            ax.bar(group * 8 + i, r[key][basis], width=.82,
                   color=BLUE if r["arm"] == "luna" else ORANGE)
    ax.bar(16, data["baseline"][basis], color=GREY, width=.82)
    ax.bar(21, data["constant_P"]["valid_substitutions_only"][basis], color=PURPLE, width=.82)
    ax.set_ylim(0, .68)
    ax.set_xticks([2.5, 10.5, 16, 21], ["Model site\nrandom residue", "Model residue\nrandom position",
                                      "Baseline", "P policy"])
    ax.tick_params(axis="x", labelsize=7, length=0)
    ax.set_ylabel("Feasible fraction")
    ax.grid(axis="y", color="#E4E9EC", linewidth=.5); ax.set_axisbelow(True)


def save(fig, out, name, multi=False):
    if multi:
        qa = os.environ.get("NATURE_FIGURE_QA_DIR")
        if not qa: raise RuntimeError("Set NATURE_FIGURE_QA_DIR for the panel-alignment check")
        sys.path.insert(0, qa)
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=out / (name + ".alignment.json"), strict=True)
    fig.savefig(out / (name + ".pdf"), format="pdf", metadata=META)
    if os.environ.get("FIGURE_PREVIEW_DIR"):
        preview = Path(os.environ["FIGURE_PREVIEW_DIR"]); preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / (name + ".svg"), format="svg")
        fig.savefig(preview / (name + ".png"), dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    source = subprocess.check_output(["git", "show", "HEAD:results/derived/position_residue_bases_v1_results.json"], cwd=ROOT)
    data = json.loads(source); runs = data["runs"]
    ordered = [next(r for r in runs.values() if r["arm"] == arm and r["seed"] == seed)
               for arm in ("luna", "claude") for seed in range(3)]
    residues = sorted({aa for r in ordered for aa in r["first_introduced"]})
    assert all(sum(r["first_introduced"].values()) == 73 for r in ordered)
    assert data["constant_P"]["valid_substitutions_only"]["n_slots"] == 455

    fig = plt.figure(figsize=(7.2, 7.0))
    grid = fig.add_gridspec(2, 2, hspace=.64, wspace=.38)
    ax = fig.add_subplot(grid[0, :]); heat = [fig.add_subplot(grid[1, i]) for i in range(2)]
    fig.subplots_adjust(left=.10, right=.96, bottom=.14, top=.88)
    fig.suptitle("Position and residue contributions to feasibility", x=.10, ha="left", fontsize=11, fontweight="bold")
    bars(ax, data, ordered, "per_start")
    ax.set_title("A   Equal weight per start", loc="left", fontsize=9, fontweight="bold")
    for ax, arm, title in zip(heat, ("luna", "claude"), ("B   Luna: introduced residue", "C   Claude: introduced residue")):
        values = [[r["first_introduced"].get(aa, 0) for aa in residues]
                  for r in ordered if r["arm"] == arm]
        for y, row in enumerate(values):
            for x, n in enumerate(row):
                ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1,
                                          facecolor=plt.cm.Blues(n / 73), edgecolor="none"))
                ax.text(x, y, str(n), ha="center", va="center", fontsize=7,
                        color="white" if n > 36 else "#26354A")
        ax.set_xlim(-.5, len(residues) - .5); ax.set_ylim(2.5, -.5)
        ax.set_xticks(range(len(residues)), residues)
        ax.set_yticks(range(3), ["Seed 0", "Seed 1", "Seed 2"])
        ax.set_xlabel("Residue introduced in first proposal")
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
        ax.tick_params(length=0, labelsize=7)
    fig.text(.10, .075, "Luna: blue; Claude: orange. Three bars per model are seeds 0, 1, 2. Heatmaps: counts / 73.", fontsize=7)
    fig.text(.10, .045, "Random positions and residues exclude unchanged sequences; each start has equal weight.", fontsize=7)
    save(fig, args.output_dir, "figure_mechanism", multi=True)

    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    fig.subplots_adjust(left=.11, right=.97, bottom=.30, top=.81)
    bars(ax, data, ordered, "pooled")
    ax.set_title("Mechanism controls: pooled valid candidates", loc="left", fontsize=10, fontweight="bold", pad=12)
    fig.text(.11, .10, "Luna: blue; Claude: orange. Three bars per model are seeds 0, 1, 2.", fontsize=7)
    fig.text(.11, .055, "Random positions and residues exclude unchanged sequences.", fontsize=7)
    save(fig, args.output_dir, "figure_mechanism_si_pooled")
    print("Wrote per-start main and pooled-candidate SI vector PDFs from committed summary.")


if __name__ == "__main__":
    main()
