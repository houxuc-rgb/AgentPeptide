# Data and reproducibility

This release provides the code, analysis scripts, and recorded outputs for the Pepti-Agent study. Run commands from the repository root. The released run records and scores are predictions, not experimental measurements. No model or controller is started by the two commands below.

`RELEASE_CONTENTS.csv` lists the files added or changed for this release, with byte counts and SHA-256 values; it does not list itself or the unchanged files inherited from the public repository.

```bash
python experiments/analysis/check_public_index.py
python experiments/analysis/reproduce_public_tables.py
```

The first checks the two manuscript indexes and the recorded Git blob IDs. The historical inventory lists 100 files; `results/derived/RESULTS_MANIFEST.md` is intentionally excluded because it is an internal editorial tracing narrative. Its machine-readable counterpart and the two manuscript indexes are included. The second reports the pool partition, Table 2 cost summaries, SI S5-S7 tabulated inputs, S8 stored permutation results, and S9-S10 summaries recalculated from per-start and homopolymer rows. The original S8 permutation analysis is `experiments/analysis/generator_heterogeneity_v1.py`; it executes 100,000 permutations per arm and writes results under `results/derived/`.

To recompute S5-S7 from the full stored edit enumerations and rerun the 0.60 score-blind analysis (the latter requires SciPy):

```bash
PYTHONPATH=. AGENTP_HARNESS_CONFIG=experiments/config/harness_released.toml python experiments/analysis/length_tables_a2.py experiments/runs/v1_neighbourhoods_73__20261127T041737Z experiments/runs/v1_aggressive_space_73__20261127T171402Z
PYTHONPATH=. AGENTP_HARNESS_CONFIG=experiments/config/harness_released_nf060.toml python experiments/analysis/d5_scoreblind_v1.py
```

The historical length script calls the 0.50 boundary pre-registered in its console output. The manuscript instead calls it the primary analysis boundary; the draft registration was not signed. Its numerical calculation is unchanged.

To redraw the four main result figures from the committed JSON inputs (requires matplotlib):

```bash
python experiments/analysis/replot_public_figures.py --output-dir /tmp/pepti-agent-figures
```

The wrapper uses the unchanged original plotting scripts and deliberately skips their optional external panel-alignment auditor, which is not included. The original PDFs, alignment reports and original-script SHA-256 records are in `results/derived/`. Font and matplotlib versions can change the output bytes. The workflow illustration is separate from these result figures.

### Inputs and scope

* `results/derived/e1b_pool300_per_start.csv` records the 300 original sequences and starting predictor scores; `data/starts_v1_73.json` is the exact selected start file. `results/derived/margin_arms_v1.csv` includes initial and terminal scores for 1,168 start-run records.
* `results/derived/` contains the acceptance-filter outputs, selector comparison, external predictor scores and correlations, score-blind summaries, SI table data, plotting inputs and PDFs. Original analysis scripts are under `experiments/analysis/`; some require external model packages or additional data and should not be interpreted as offline-only commands.
* `experiments/runs/` contains the 73-start substitution and insertion/deletion enumerations and the 0.60 threshold scan, including their manifests. `experiments/feedback_refine/runs/` contains 38 completed runs: 16 primary-boundary controller and random runs, 12 scored/blind ablation runs, and 10 random runs at 0.60. These have manifests, result rows, event logs and traces; the 18 controller runs also include recorded model responses. Predictor cache databases, pilot runs and the two aborted attempts are not included. Original records include local path strings; paths are not credentials. The official 73-start file is unmodified because manifests identify its checksum.
* `results/derived/trivial_polar_v1_raw.json.gz` and associated per-start, run-cost and homopolymer CSVs contain the fixed-policy inputs to Tables 2, S9 and S10. No fixed-policy per-run manifests are claimed here.
* The S6.7 threshold scan and completed run manifests can be inspected in this tree. `provenance/scoreblind_prereg_section_57.md` and `scoreblind_prereg_section_58.md` reproduce only the relevant pre-registration sections from the local historical audit. The cited historical commits belong to a separate, unpublished analysis history and are not ancestors of this public branch; their timestamps and original commit membership cannot be independently verified from this branch alone. `provenance/HISTORY.md` records their original identities and the limits of the extracts.

### Checkpoints and external predictors

The PeptideBERT source is <https://github.com/ChakradharG/PeptideBERT>; an independently verified download URL for the exact three in-loop weights was not established. The nine SHA-256 values for the files used in this work are in the `[released.sha256]` section of `experiments/config/checkpoints.toml`. They identify the local files used, not a verified official release. The weights and their training splits are not included. The generator checkpoints are <https://huggingface.co/aayush14/PeptideGPT_non_fouling>, <https://huggingface.co/aayush14/PeptideGPT_non_hemolytic> and <https://huggingface.co/aayush14/PeptideGPT_soluble>.

The external comparisons refer to <https://github.com/ur-whitelab/peptide-dashboard> (commit `b02d011a`) and HemoPI2 (commit `2b67a5c8`; <https://doi.org/10.5281/zenodo.14676712>); neither external model nor its weights is redistributed here. The supplied held-out CSVs permit inspection of recorded scores, but do not replace the external tools and their dependencies. Check upstream terms before redistributing model weights.

AgentPeptide is an MCP server and local CLI for peptide design workflows. It combines:

- PeptideGPT generators for non-hemolytic, soluble, and non-fouling sequence proposals
- Local PeptideBERT predictors for hemolysis, solubility, and non-fouling scoring
- Mutation tools for iterative refinement with either an LLM or ESM2
- MCP prompts that guide tool selection and multi-step optimisation

## Requirements

- Python 3.10+
- Local checkpoint files for the PeptideBERT predictors
- `OPENAI_API_KEY` if you want to use `--transport cli`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment

Set the predictor checkpoint directory explicitly before starting the server:

```bash
export AGENTPMCP_CHECKPOINTS_DIR=/path/to/checkpoints
```

The directory should contain subfolders such as:

- `hemo-0328_1451`
- `sol-0114_1359`
- `nf-0210_0959`

If you want to use the interactive CLI refinement loop, also set:

```bash
export OPENAI_API_KEY=...
```

## Running

Start in CLI mode when launched from a terminal:

```bash
python server.py
```

Run as an MCP stdio server:

```bash
python server.py --transport stdio
```

Run as an MCP SSE server:

```bash
python server.py --transport sse --port 8000
```

## Exposed tools

- `generate_non_hemolytic_peptide`
- `generate_soluble_peptide`
- `generate_non_fouling_peptide`
- `predict_hemolysis`
- `predict_solubility`
- `predict_non_fouling`
- `llm_mutate_sequence`
- `esm2_mutate_sequence`
- `evaluate_results`

## Notes

- The predictors expect amino-acid sequences as plain text, newline/comma-separated text, or JSON.
- The generator models are loaded from Hugging Face on first use.
- Checkpoints are not included in this repository.
