"""Check historical inventory paths and Git blob IDs without contacting a server."""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[2]
expected_omissions = {'results/derived/RESULTS_MANIFEST.md'}
with (root / 'COMMITTED_RESULTS_INVENTORY.csv').open(encoding='utf-8-sig', newline='') as f:
    entries = list(csv.DictReader(f))
missing, mismatch = [], []
for entry in entries:
    path = root / entry['committed_path']
    if not path.is_file():
        missing.append(entry['committed_path'])
        continue
    content = path.read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
    if blob != entry['git_blob']:
        mismatch.append((entry['committed_path'], entry['git_blob'], blob))
with (root / 'SOURCE_DATA_INDEX.csv').open(encoding='utf-8-sig', newline='') as f:
    source = list(csv.DictReader(f))
source_missing = sorted({r['committed_path'] for r in source if r['committed_path'] and not (root / r['committed_path']).is_file()})
source_mismatch = []
for entry in source:
    if not entry['committed_path'] or not (root / entry['committed_path']).is_file():
        continue
    content = (root / entry['committed_path']).read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
    if blob != entry['git_blob']:
        source_mismatch.append(entry['quantity_id'])
print('Inventory:', len(entries), 'rows; missing:', missing, '; blob mismatches:', mismatch)
print('Source index:', len(source), 'rows; missing referenced paths:', source_missing, '; blob mismatches:', source_mismatch)
assert set(missing) == expected_omissions and not mismatch and not source_missing and not source_mismatch
