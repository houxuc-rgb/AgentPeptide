"""Render paper result figures from committed data, without the optional layout auditor."""
import argparse
from pathlib import Path
import figure_revision_core_v1 as core
import figure_mechanism_v1 as mechanism

parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

# The original scripts and figure hashes remain unchanged. Their external alignment
# auditor is not distributed here; the released alignment reports remain available.
core_save = core.save
mechanism_save = mechanism.save
core.save = lambda fig, out, name, multi=False: core_save(fig, out, name, multi=False)
mechanism.save = lambda fig, out, name, multi=False: mechanism_save(fig, out, name, multi=False)
core.pool(args.output_dir)
core.sweep(args.output_dir)
core.lengths(args.output_dir)
import sys
sys.argv = [sys.argv[0], '--output-dir', str(args.output_dir)]
mechanism.main()
print('Original layout auditor was not run; compare released alignment reports separately.')
