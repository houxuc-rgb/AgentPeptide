"""Three revision figures drawn only from committed summary outputs.

The plotting script does not re-evaluate candidates, call predictors or calculate
experimental summary statistics. Set NATURE_FIGURE_QA_DIR to the directory containing
the optional external panel-alignment auditor before rendering.
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
INK, BLUE, ORANGE, GREY = "#26354A", "#357B9C", "#D07949", "#B2BBC4"
METADATA = {"Creator": "Matplotlib", "CreationDate": dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc),
            "ModDate": dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)}


def blob(path):
    return subprocess.check_output(["git", "show", "HEAD:" + path], cwd=ROOT)


def save(fig, out, name, multi=False):
    if multi:
        qa_dir = os.environ.get("NATURE_FIGURE_QA_DIR")
        if not qa_dir:
            raise RuntimeError("Set NATURE_FIGURE_QA_DIR for the panel-alignment check")
        sys.path.insert(0, qa_dir)
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=out / (name + ".alignment.json"), strict=True)
    fig.savefig(out / (name + ".pdf"), format="pdf", metadata=METADATA)
    if os.environ.get("FIGURE_PREVIEW_DIR"):
        preview = Path(os.environ["FIGURE_PREVIEW_DIR"])
        preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / (name + ".svg"), format="svg")
        fig.savefig(preview / (name + ".png"), dpi=300)
    plt.close(fig)


def pool(out):
    source = json.loads(blob("results/derived/e1b_pool300_results.json"))["E1_baseline"]
    assert (source["n"], source["infeasible"], source["feasible"]) == (300, 73, 227)
    fail = source["infeasible_by_failing_set"]
    pools = source["per_pool"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.4), gridspec_kw={"wspace": 0.42})
    fig.subplots_adjust(left=.08, right=.98, bottom=.27, top=.82)
    fig.suptitle("Composition of the 300-peptide pool", x=.08, ha="left", fontsize=11, fontweight="bold")
    x = ["Feasible", "Infeasible"]
    vals = [source["feasible"], source["infeasible"]]
    axes[0].bar(x, vals, color=[GREY, BLUE], width=.62)
    axes[0].set_title("A   Pool selection", loc="left", fontweight="bold")
    axes[0].set_ylim(0, 260); axes[0].set_ylabel("Peptides")
    for i, y in enumerate(vals): axes[0].text(i, y + 7, str(y), ha="center", fontsize=8)
    labels = ["NF", "Hem", "Sol", "NF+Hem", "NF+Sol"]
    values = [fail["nonfouling"], fail["hemolysis"], fail["solubility"],
              fail["hemolysis+nonfouling"], fail["nonfouling+solubility"]]
    axes[1].bar(range(5), values, color=BLUE, width=.65)
    axes[1].set_xticks(range(5), labels, rotation=90, ha="right", rotation_mode="anchor")
    axes[1].set_ylim(0, 68); axes[1].set_title("B   Failure pattern", loc="left", fontweight="bold")
    axes[1].set_ylabel("Infeasible starts")
    for i, y in enumerate(values): axes[1].text(i, y + 1.5, str(y), ha="center", fontsize=7)
    labels = ["Hem", "NF", "Sol"]
    values = [pools[k]["infeasible"] for k in ("hem", "nf", "sol")]
    axes[2].bar(labels, values, color=ORANGE, width=.62)
    axes[2].set_ylim(0, 58); axes[2].set_title("C   Source generator", loc="left", fontweight="bold")
    axes[2].set_ylabel("Infeasible starts")
    for i, y in enumerate(values): axes[2].text(i, y + 1.5, str(y), ha="center", fontsize=8)
    fig.text(.08, .06, "Each source pool contains 100 sequences. NF, nonfouling; Hem, hemolysis; Sol, solubility.", fontsize=7)
    save(fig, out, "figure_pool_partition", multi=True)


def sweep(out):
    d = json.loads(blob("results/derived/sweep_c3_results.json"))
    pts = d["sweeps"]["N"]["points"]
    x, y = [r["value"] for r in pts], [r["ceiling_d1_sub"] for r in pts]
    assert x == [.2, .3, .4, .5, .6, .7, .8] and y == [73, 73, 73, 70, 61, 46, 27]
    fig, ax = plt.subplots(figsize=(5.7, 3.6))
    fig.subplots_adjust(left=.14, right=.95, bottom=.22, top=.80)
    ax.plot(x, y, color=BLUE, marker="o", lw=2, ms=5)
    ax.set(xlabel="Nonfouling threshold", ylabel="Starts with a feasible neighbour (of 73)",
           xlim=(.17, .83), ylim=(0, 82), xticks=x, yticks=[0, 20, 40, 60, 73])
    ax.set_title("Nonfouling threshold scan", loc="left", fontsize=11, fontweight="bold", pad=16)
    ax.grid(axis="y", color="#E4E9EC", lw=.5); ax.set_axisbelow(True)
    fig.text(.14, .07, "Bound: fixed-length single-shot exhaustive substitution search only.", fontsize=8, color=INK)
    fig.text(.14, .025, "Solubility and hemolysis thresholds are held at 0.50.", fontsize=7, color=INK)
    save(fig, out, "figure_nonfouling_threshold")


def lengths(out):
    rates = json.loads(blob("results/derived/length_tables_a2_results.json"))["T3_rate_by_parent_length"]
    table = blob("results/derived/threshold_sweep_stdout.txt").decode("utf-8")
    section = table.split("=== length bias controlled:", 1)[1].split("=== mean score", 1)[0]
    counts = {}
    for line in section.splitlines():
        m = re.match(r"\s*(\d+)\s+(\d+)\s+\d+\s+\d", line)
        if m: counts[int(m[1])] = int(m[2])
    assert counts == {4: 1, 5: 40, 6: 5, 7: 8, 8: 10, 9: 6, 11: 3}
    delta = json.loads(blob("results/derived/raw_score_tables_v1_results.json"))["T4_ins_minus_sub_by_parent_length"]
    p4 = next(r for r in delta["rows"] if r["parent_length"] == 4)
    assert p4["ins_minus_sub_3dp"] == .367
    lens = list(counts); xx = list(range(len(lens)))
    sub = [rates[str(k)]["sub"]["rate"] for k in lens]
    ins = [rates[str(k)]["ins"]["rate"] for k in lens]
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    fig.subplots_adjust(left=.12, right=.97, bottom=.20, top=.79)
    width = .34
    ax.bar([i-width/2 for i in xx], sub, width=width, color=BLUE, label="Substitution")
    ax.bar([i+width/2 for i in xx], ins, width=width, color=ORANGE, label="Insertion")
    ax.set(ylim=(0, .81), ylabel="Feasible fraction", xlabel="Parent length (number of starts)")
    ax.set_xticks(xx, [f"{k}\n(n={counts[k]})" for k in lens])
    ax.set_title("Edit-space feasibility by parent length", loc="left", fontsize=11, fontweight="bold", pad=14)
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=7)
    ax.text(0, .715, "Difference +0.367", ha="center", fontsize=7, color=INK)
    ax.grid(axis="y", color="#E4E9EC", lw=.5); ax.set_axisbelow(True)
    save(fig, out, "figure_edit_space_by_length")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pool(args.output_dir); sweep(args.output_dir); lengths(args.output_dir)
    print("Wrote three vector PDFs from committed summary blobs.")


if __name__ == "__main__":
    main()
