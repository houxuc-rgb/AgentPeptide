"""PredictorProxy: the ONLY way experiment code may obtain property predictions.

No other module may import or call the solubility / non-fouling / hemolysis
models.  The proxy provides a persistent cache, call counting bound to a
``Budget``, and batched inference.

Cache
-----
sqlite, key = (model_version, sequence), value = RAW sigmoid output of that
property's checkpoint.  Calibration is applied AFTER the cache, so changing the
calibration never needs a recompute and the raw scale is always available for
sensitivity analysis (AUDIT.md section 9, option A with raw kept).

``model_version`` = ``<run_name>:<sha256[:16] of model.pt>``.

Hemolysis calibration
---------------------
Piecewise linear, raw 0.40 -> 0, 0.55 -> 0.5, 0.80 -> 1.0, clamped to [0, 1].
These constants are identical to the uncommitted ``tools/predict_hemolysis.py``
that produced every number in the submitted manuscript (verified to 4 decimals
on 12 stored sequences, AUDIT.md section 9) and are cross-checked against that
implementation in ``tests/test_predictors.py``.  The paper never disclosed them.

Counting
--------
See ``budget.py``: one call = one cache-miss forward of one sequence through
one property model.  Duplicate sequences inside one request are evaluated once.
A request that would exceed the budget raises ``BudgetExhausted`` before any
forward pass runs (nothing is charged, nothing is cached).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from .budget import Budget
from .checkpoints import resolve_dir
from .config import calibrate_with, load_config

PROPERTIES = ("solubility", "nonfouling", "hemolysis")

# Checkpoint run names (same as tools/predict_*.py).
CHECKPOINT_RUNS = {
    "solubility": "sol-0114_1359",
    "nonfouling": "nf-0210_0959",
    "hemolysis": "hemo-0328_1451",
}
# Author-released PeptideBERT checkpoints (predictor "released").  Directory layout: <dir>/{hemo,nf,sol}/{model.pt,config.yaml,network.py}.
RELEASED_TASKS = {"solubility": "sol", "nonfouling": "nf", "hemolysis": "hemo"}
# Where the weights live is NOT decided here: `checkpoints.resolve_dir` is the one resolver (explicit argument >
# the backend's environment variable > the first existing `default_dir` in experiments/config/checkpoints.toml).
# A hard-coded default in this module would re-introduce the single-machine assumption that the list there removes.
# Training / tutorial preprocessing of PeptideBERT (data/convert_encodings.py, tutorial.ipynb): residue -> id, NO [CLS]/[SEP],
# right padding with 0, attention mask = ids != 0.  The ProtBERT-tokenizer path used for the self-trained models adds [CLS]/[SEP]
# and loses discrimination for hemolysis/solubility (AUDIT 22), so the released backend does NOT use it.
_RELEASED_VOCAB = {c: i for i, c in enumerate(
    ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'L', 'A', 'G', 'V', 'E', 'S', 'I', 'K', 'R', 'D', 'T', 'P', 'N',
     'Q', 'F', 'Y', 'M', 'H', 'C', 'W'])}

_CFG = load_config()
_CAL = _CFG.calibration  # experiments/config/harness.toml [calibration]; never hard-code here
HEM_RAW_LO, HEM_RAW_MID, HEM_RAW_HI = _CAL.hem_raw_lo, _CAL.hem_raw_mid, _CAL.hem_raw_hi

_VALID_SEQ = re.compile(r"^[A-Z]+$")


def calibrate_hemolysis(raw: float) -> float:
    """Raw hemolysis sigmoid -> calibrated scale used by all manuscript numbers (map lives in config.calibrate_with)."""
    return calibrate_with(_CAL, raw)


# backend: (property, [sequences]) -> [raw probabilities]
Backend = Callable[[str, List[str]], List[float]]


def _file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class _GpuBackend:
    """Default backend: PeptideBERT checkpoints via the repo's shared utilities.

    Uses ``tools.prediction_utils`` (batched inference) and deliberately NOT the
    ``tools.predict_*`` wrappers, which would apply calibration inside.
    """

    def __init__(self, checkpoints_dir: str, batch_size: int):
        from .checkpoints import verify
        verify("ours", checkpoints_dir)   # raises CheckpointMismatchError if the weights are not the recorded ones
        self.checkpoints_dir = checkpoints_dir
        self.batch_size = batch_size
        self._loaded: Dict[str, tuple] = {}

    def _get(self, prop: str):
        if prop not in self._loaded:
            from tools.prediction_utils import load_predictor  # repo root must be on sys.path
            self._loaded[prop] = load_predictor(CHECKPOINT_RUNS[prop], self.checkpoints_dir)
        return self._loaded[prop]

    def __call__(self, prop: str, seqs: List[str]) -> List[float]:
        from tools.prediction_utils import run_prediction
        model, tok, cfg, device = self._get(prop)
        preds = run_prediction(
            model, tok, cfg, device, seqs,
            batch_size=self.batch_size,
            max_length=int(cfg.get("max_length", 256)),
            space_tokens=bool(cfg.get("space_tokens", False)),
        )
        return [float(p["p_positive"]) for p in preds]


class _ReleasedBackend:
    """Backend for the author-released checkpoints: training-faithful preprocessing, returns the model's OWN output p
    (single sigmoid; no second sigmoid, no calibration).  Only the 20 standard residues are accepted.

    TWO RELEASE LAYOUTS (AUDIT 40).  The two PeptideBERT releases do not store their weights the
    same way, and they are not the same architecture either:

      * v2.0  hidden 256, 8 layers, 8 heads.  Two separate state dicts, ``bert_state_dict``
              (unprefixed, 135 keys) and ``head_state_dict`` (``0.weight`` / ``0.bias``).
      * v1.0  hidden 480, 12 layers, 12 heads.  ONE ``model_state_dict`` (202 keys) carrying the
              module prefixes ``protbert.`` and ``head.0.``, plus a stale ``position_ids`` buffer.

    ``_get`` selects on the keys the file actually has and loads with ``strict=True`` onto the net
    that THIS checkpoint's own ``config.yaml`` and ``network.py`` built, so an architecture
    disagreement aborts rather than being absorbed.  The sigmoid is inside the checkpoint's own
    ``network.py`` head in both releases, so neither path adds one.
    """

    def __init__(self, released_dir: str, batch_size: int):
        from .checkpoints import verify
        verify("released", released_dir)  # raises CheckpointMismatchError if the weights are not the recorded ones
        self.released_dir = released_dir
        self.batch_size = batch_size
        self._loaded: Dict[str, object] = {}
        #: property -> which of the two layouts its checkpoint used.  Recorded in run manifests:
        #: "which weights" and "how they were loaded" are both part of a result's provenance.
        self.checkpoint_layouts: Dict[str, str] = {}

    def _get(self, prop: str):
        if prop not in self._loaded:
            import importlib.util
            import torch
            import yaml
            task = RELEASED_TASKS[prop]
            d = Path(self.released_dir) / task
            spec = importlib.util.spec_from_file_location(f"released_network_{task}", d / "network.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cfg = yaml.load(open(d / "config.yaml"), Loader=yaml.FullLoader)
            cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
            net = mod.create_model(cfg)
            # checkpoint pickle globals inspected (AUDIT 21/22): OrderedDict, tensor rebuild, numpy scalar only
            ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
            # Select on the keys the file HAS -- not try/except, not a config flag.  A file matching
            # neither layout is a stop: guessing at a state dict is how a result silently comes from
            # partially-initialised weights.
            if "bert_state_dict" in ck and "head_state_dict" in ck:
                layout = "split_bert_head"           # v2.0
                net.protbert.load_state_dict(ck["bert_state_dict"], strict=True)
                net.head.load_state_dict(ck["head_state_dict"], strict=True)
            elif "model_state_dict" in ck:
                layout = "single_model_state_dict"   # v1.0
                state = dict(ck["model_state_dict"])
                # `position_ids` is a CONSTANT arange buffer that transformers stopped persisting
                # (non-persistent since 4.31), so a checkpoint saved under an older version carries
                # a key the live model no longer declares and strict=True would reject.  Dropping it
                # changes no computation -- but only if it really is that constant, so it is checked
                # before being dropped and anything else in that slot aborts the load.  Dropped only
                # when the live model does not expect the key; if it does, strict=True loads it.
                k = "protbert.embeddings.position_ids"
                if k in state and k not in net.state_dict():
                    pos = state.pop(k)
                    want = torch.arange(pos.numel(), dtype=pos.dtype).reshape(pos.shape)
                    if not torch.equal(pos, want):
                        raise ValueError(
                            f"{d / 'model.pt'}: {k} is not the constant arange buffer "
                            f"(shape {tuple(pos.shape)}); refusing to drop it")
                net.load_state_dict(state, strict=True)
            else:
                raise ValueError(
                    f"{d / 'model.pt'}: unrecognised checkpoint layout; top-level keys {sorted(ck)!r}. "
                    "Expected 'bert_state_dict'+'head_state_dict' (PeptideBERT v2.0) or "
                    "'model_state_dict' (v1.0).  Do not relax strict loading to make a file fit.")
            net.to(cfg["device"]).eval()
            self.checkpoint_layouts[prop] = layout
            self._loaded[prop] = (net, cfg["device"])
        return self._loaded[prop]

    def __call__(self, prop: str, seqs: List[str]) -> List[float]:
        import torch
        net, device = self._get(prop)
        out: List[float] = []
        with torch.inference_mode():
            for i in range(0, len(seqs), self.batch_size):
                batch = seqs[i:i + self.batch_size]
                ids = []
                for s in batch:
                    bad = [c for c in s if c not in _RELEASED_VOCAB or _RELEASED_VOCAB[c] < 5]
                    if bad:
                        raise ValueError(f"residue(s) {sorted(set(bad))} not supported by the released predictor: {s!r}")
                    ids.append([_RELEASED_VOCAB[c] for c in s])
                L = max(map(len, ids))
                x = torch.tensor([r + [0] * (L - len(r)) for r in ids], dtype=torch.long, device=device)
                p = net(x, (x != 0).long()).squeeze(-1).float().cpu().tolist()
                out.extend(float(v) for v in p)
        return out


class PredictorProxy:
    def __init__(
        self,
        budget: Budget,
        cache_path: Path | str,
        *,
        checkpoints_dir: Optional[str] = None,
        batch_size: int = 64,
        backend: Optional[Backend] = None,
        model_versions: Optional[Dict[str, str]] = None,
        predictor: Optional[str] = None,
        released_dir: Optional[str] = None,
    ):
        self.predictor = predictor or _CFG.scoring.predictor   # "ours" | "released" (experiments/config/harness*.toml [predictor])
        if self.predictor not in ("ours", "released"):
            raise ValueError(f"unknown predictor {self.predictor!r}")
        # Resolve ONLY the backend this proxy will use.  Both were resolved eagerly, which after
        # resolve_dir stopped guessing meant a released-predictor run aborted unless the operator
        # also named the self-trained weights -- weights it never loads.  Demanding a path for an
        # unused backend is not strictness, it is an invitation to set a wrong value to get past
        # the error.  The dir for the OTHER backend stays None and is never consulted.
        self._dir_arg = {"released": released_dir, "ours": checkpoints_dir}
        active = str(resolve_dir(self.predictor, self._dir_arg[self.predictor]))
        self.released_dir = active if self.predictor == "released" else None
        self.checkpoints_dir = active if self.predictor == "ours" else None
        self.budget = budget
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._backend = backend
        self._batch_size = batch_size
        self._versions = dict(model_versions) if model_versions else None
        self._db = sqlite3.connect(str(self.cache_path))
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS raw_predictions ("
            "model_version TEXT NOT NULL, sequence TEXT NOT NULL, p_raw REAL NOT NULL, "
            "PRIMARY KEY (model_version, sequence))")
        self._db.commit()

    # ------------------------------------------------------------------ versions
    @property
    def active_dir(self) -> str:
        """The checkpoint directory of the backend in use.  The other one is never resolved."""
        return self.released_dir if self.predictor == "released" else self.checkpoints_dir

    @property
    def model_versions(self) -> Dict[str, str]:
        if self._versions is None:
            # Identity of the weights, BEFORE any cache lookup: a cache-only run must not escape the check.
            from .checkpoints import verify
            verify(self.predictor, self.active_dir)
            sidecar = self.cache_path.with_name("model_hashes.json")
            known = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            versions = {}
            for prop, run in CHECKPOINT_RUNS.items():
                if self.predictor == "released":
                    run = f"released-{RELEASED_TASKS[prop]}"
                    ckpt = Path(self.released_dir) / RELEASED_TASKS[prop] / "model.pt"
                else:
                    ckpt = Path(self.checkpoints_dir) / run / "model.pt"
                st = ckpt.stat()
                key = f"{ckpt}|{st.st_size}|{int(st.st_mtime)}"
                if key not in known:
                    known[key] = _file_sha256(ckpt)
                versions[prop] = f"{run}:{known[key][:16]}"
            sidecar.write_text(json.dumps(known, indent=1))
            self._versions = versions
        return self._versions

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _clean(seq: str) -> str:
        s = seq.strip().upper().replace(" ", "")
        if not s or not _VALID_SEQ.match(s):
            raise ValueError(f"invalid sequence: {seq!r}")
        return s

    def _backend_fn(self) -> Backend:
        if self._backend is None:
            self._backend = (_ReleasedBackend(self.released_dir, self._batch_size) if self.predictor == "released"
                             else _GpuBackend(self.checkpoints_dir, self._batch_size))
        return self._backend

    def _lookup(self, version: str, seqs: Sequence[str]) -> Dict[str, float]:
        found: Dict[str, float] = {}
        for i in range(0, len(seqs), 500):
            chunk = list(seqs[i:i + 500])
            q = ",".join("?" * len(chunk))
            rows = self._db.execute(
                f"SELECT sequence, p_raw FROM raw_predictions WHERE model_version=? AND sequence IN ({q})",
                [version, *chunk]).fetchall()
            found.update(rows)
        return found

    # ------------------------------------------------------------------ API
    def predict_raw(self, sequences: Iterable[str],
                    properties: Sequence[str] = PROPERTIES) -> Dict[str, Dict[str, float]]:
        """{sequence: {property: raw sigmoid}} for the requested properties."""
        for p in properties:
            if p not in CHECKPOINT_RUNS:
                raise ValueError(f"unknown property {p!r}")
        seqs = list(dict.fromkeys(self._clean(s) for s in sequences))  # dedupe, keep order

        cached: Dict[str, Dict[str, float]] = {p: {} for p in properties}
        missing: Dict[str, List[str]] = {}
        hits = 0
        for p in properties:
            cached[p] = self._lookup(self._ver(p), seqs)
            hits += len(cached[p])
            missing[p] = [s for s in seqs if s not in cached[p]]

        n_miss = sum(len(v) for v in missing.values())
        self.budget.charge_predictor(n_miss)  # raises BudgetExhausted before any forward
        self.budget.record_cache_hits(hits)

        for p in properties:
            if not missing[p]:
                continue
            ver = self._ver(p)
            raw = self._backend_fn()(p, missing[p])
            if len(raw) != len(missing[p]):
                raise RuntimeError("backend returned wrong number of predictions")
            self._db.executemany(
                "INSERT OR REPLACE INTO raw_predictions VALUES (?,?,?)",
                [(ver, s, float(r)) for s, r in zip(missing[p], raw)])
            self._db.commit()
            cached[p].update(zip(missing[p], map(float, raw)))

        return {s: {p: cached[p][s] for p in properties} for s in seqs}

    def _ver(self, prop: str) -> str:
        return self.model_versions[prop]

    def predict(self, sequences: Iterable[str],
                properties: Sequence[str] = PROPERTIES) -> Dict[str, Dict[str, float]]:
        """Like ``predict_raw`` but hemolysis is on the calibrated scale.

        The raw hemolysis value is kept under ``hemolysis_raw``.
        """
        raw = self.predict_raw(sequences, properties)
        out: Dict[str, Dict[str, float]] = {}
        for s, d in raw.items():
            r = dict(d)
            if "hemolysis" in r:
                r["hemolysis_raw"] = r["hemolysis"]
                if self.predictor == "ours":     # released: the value is the model's p, no calibration exists for it
                    r["hemolysis"] = calibrate_hemolysis(r["hemolysis"])
            out[s] = r
        return out

    def close(self) -> None:
        self._db.close()
