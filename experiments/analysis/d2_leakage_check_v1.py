"""D2 leakage check on the prompts a run ACTUALLY sent, not on the template.

AUDIT 58.3 requires that the check be redone against the generated blind prompt once the
arm exists.  The runs do not store prompt text -- only `prompt_sha256` in
`llm_responses.jsonl` -- so this script reconstructs each prompt from the run's own records
and **asserts its sha256 against the recorded digest** before inspecting it.  That makes the
inspected string provably the one that was sent: a reconstruction error cannot produce a
false clean, it produces a digest mismatch and a failure.

Per prompt, two things are then checked:

  * a POSITIVE enumeration -- every line of the prompt is matched against the exhaustive
    list of permitted line kinds (AUDIT 58.1), and the history and retry-note records are
    matched against the exhaustive list of permitted keys.  Anything unlisted fails, so a
    future field added to either record cannot slip past a blacklist.
  * a NEGATIVE scan -- the ablated content and any paraphrase of it: numeric score values,
    the `scores`/`delta` keys, the original accept-reason strings, direction-of-change
    wording, and boundary-proximity wording.

The threshold numerals and the target name are permitted by construction: `Thresholds` and
`Target` are kept deliberately, and `Target` is the categorical residual leak declared in
advance (AUDIT 57.2, 58.1 #5).  So this script does NOT treat them as leaks; it reports
them as the declared residue.

Read-only.  No model is loaded, no LLM is called, nothing is written into any run.

Usage:
  python experiments/analysis/d2_leakage_check_v1.py <run> [<run> ...] [--json out.json]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiments.feedback_refine.optimizer import build_proposal_prompt
# The digest is taken over the whole `messages` list, not the bare string. Import the
# harness's own function rather than reimplementing it, so the two cannot drift apart.
from experiments.harness.optimizers.agent import _prompt_digest

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments" / "feedback_refine" / "runs"

PROPS = ("solubility", "nonfouling", "hemolysis")

# ---- the positive enumeration (AUDIT 58.1) ---------------------------------------------

LINE_KINDS = (
    ("task", re.compile(r"^You are a peptide refinement proposer\. .*never propose an evaluated sequence\.$")),
    ("current_sequence", re.compile(r"^Current sequence: [ACDEFGHIKLMNPQRSTVWY]+$")),
    ("current_scores", re.compile(r"^Current scores: \{.*\}$")),
    ("thresholds", re.compile(r"^Thresholds: solubility >= [0-9.]+; nonfouling >= [0-9.]+; hemolysis <= [0-9.]+$")),
    ("target", re.compile(r"^Target: (solubility|nonfouling|hemolysis)$")),
    ("history_scored", re.compile(r"^Evaluation history, including score changes relative to each parent: \[.*\]$")),
    ("history_blind", re.compile(r"^Evaluation history: \[.*\]$")),
    ("retry_notes", re.compile(r"^Rejected proposal attempts in this round: \[.*\]$")),
    ("output_format", re.compile(r'^Use one of A C D E F G H I K L M N P Q R S T V W Y\. .*rationale":"\.\.\."\}\.$')),
)

BLIND_FORBIDDEN_LINES = ("current_scores", "history_scored")
BLIND_REQUIRED_LINES = ("task", "current_sequence", "thresholds", "target",
                        "history_blind", "retry_notes", "output_format")

HISTORY_KEYS_BLIND = {"parent", "candidate", "edit", "target", "accepted", "reason"}
HISTORY_KEYS_SCORED = HISTORY_KEYS_BLIND | {"scores", "delta"}
NOTE_KEYS = {"attempt", "reason", "sequence", "detail"}
# The full key set of `history[].edit`, enumerated from the records rather than assumed.
# AUDIT 58.1 item 7 lists "history[].edit" as one line; these are its fields. The three
# length_* fields are the geometry of the edit (how long the sequence was before and
# after, and by how much it changed), so none is predictor-derived, and all three are
# present identically in both arms. Listed here so the positive enumeration is complete:
# this script found them missing from the list, which is what the enumeration is for.
EDIT_KEYS = {"type", "position", "from", "to",
             "length_before", "length_after", "length_delta"}

# ---- the negative scan -----------------------------------------------------------------

# A score is a number in (0,1) written with >= 3 decimals. The threshold numerals are one
# or two decimals ("0.5", "0.60"), so they do not match, and positions are integers.
SCORE_NUMBER = re.compile(r"0\.\d{3,}")
ORIGINAL_REASONS = ("target_improved", "target_not_improved",
                    "previously_passing_property_failed")
DIRECTION_WORDS = ("improved", "worsened", "increased", "decreased", "higher", "lower",
                   "better", "worse", "closer", "farther", "further", "rose", "fell",
                   "gain", "drop", "delta", "margin", "still below", "still above",
                   "close to", "near the", "approaching")
BANNED_KEYS = ("\"scores\"", "\"delta\"", "\"S\"")


def read_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit("%s:%d: bad JSON: %s" % (path, ln, exc))
    return out


class Settings:
    """The threshold triple as the run recorded it, so the prompt is rebuilt at its values."""

    def __init__(self, sol_min, nf_min, hem_max):
        self.sol_min = sol_min
        self.nf_min = nf_min
        self.hem_max = hem_max


def reconstruct(run):
    """Rebuild every prompt of one run and pair it with the recorded digest.

    Walks `agent_events.jsonl` in order, per peptide, maintaining exactly the four inputs
    `_feedback_proposal` is called with. The event stream carries all of them: `target`
    gives the target, `proposal_retry` gives the notes of the current round, `feedback`
    gives the full history record (and its `scores` are the parent's scores once accepted),
    and the trace's first `evaluate` gives the start scores.
    """
    d = RUNS / run
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    cfg = man["config"]
    thr = cfg.get("thresholds") or cfg.get("thresholds_harness_units")
    settings = Settings(thr["sol_min"], thr["nf_min"], thr["hem_max"])
    blind = bool(cfg["feedback_policy"].get("score_blind", False))

    start_scores = {}
    for ev in read_jsonl(d / "trace.jsonl"):
        if ev.get("event") == "evaluate" and ev.get("parent_seq") is None:
            start_scores[ev["seq_id"]] = ev["scores"]

    digests = {}
    for rec in read_jsonl(d / "llm_responses.jsonl"):
        digests[(rec["seq_id"], rec["call_site"], rec["index"])] = rec["prompt_sha256"]

    state = defaultdict(lambda: {"seq": None, "scores": None, "target": None,
                                 "history": [], "notes": [], "n": 0})
    prompts = []
    current = None
    for ev in read_jsonl(d / "agent_events.jsonl"):
        # `llm_call` events carry no seq_id (the A5 scope limitation), so attribution is by
        # event ordering. It is exact here: the runner drives one peptide at a time, every
        # other event kind does carry seq_id, and the digest assertion below would fail
        # immediately if the attribution were wrong.
        if ev.get("seq_id"):
            current = ev["seq_id"]
        sid = ev.get("seq_id") or current
        kind = ev.get("event")
        st = state[sid]
        if st["seq"] is None and sid in start_scores:
            st["seq"] = None  # set by the first target event below
            st["scores"] = start_scores[sid]
        if kind == "target":
            st["target"] = ev["target"]
            st["seq"] = ev["sequence"]
            st["notes"] = []
        elif kind == "llm_call" and ev.get("call_site") == "llm_mutate":
            prompt = build_proposal_prompt(st["seq"], st["scores"], st["target"],
                                           list(st["history"]), list(st["notes"]),
                                           settings, score_blind=blind)
            key = (sid, "llm_mutate", st["n"])
            prompts.append({"run": run, "seq_id": sid, "index": st["n"], "blind": blind,
                            "prompt": prompt,
                            "sha256": _prompt_digest([{"role": "user", "content": prompt}]),
                            "recorded_sha256": digests.get(key)})
            st["n"] += 1
        elif kind == "proposal_retry":
            st["notes"].append({k: v for k, v in ev.items()
                                if k in NOTE_KEYS})
        elif kind == "feedback":
            rec = {k: v for k, v in ev.items()
                   if k in ("parent", "candidate", "edit", "target", "scores", "delta",
                            "accepted", "reason")}
            st["history"].append(rec)
            if rec["accepted"]:
                st["seq"] = rec["candidate"]
                st["scores"] = rec["scores"]
    return prompts, blind, man


def classify(prompt):
    kinds = []
    unknown = []
    for line in prompt.split("\n"):
        for name, rx in LINE_KINDS:
            if rx.match(line):
                kinds.append(name)
                break
        else:
            unknown.append(line)
    return kinds, unknown


def check_prompt(p):
    """Returns a list of findings; empty means clean."""
    bad = []
    prompt, blind = p["prompt"], p["blind"]

    if p["recorded_sha256"] is None:
        bad.append("no recorded digest for this call, so the prompt cannot be verified")
    elif p["sha256"] != p["recorded_sha256"]:
        bad.append("digest mismatch: rebuilt %s against recorded %s"
                   % (p["sha256"][:12], p["recorded_sha256"][:12]))
        return bad  # everything below would be inspecting the wrong string

    kinds, unknown = classify(prompt)
    for line in unknown:
        bad.append("unlisted line kind: %r" % (line[:90],))
    if blind:
        for k in BLIND_FORBIDDEN_LINES:
            if k in kinds:
                bad.append("blind prompt carries a forbidden line kind: %s" % k)
        for k in BLIND_REQUIRED_LINES:
            if k not in kinds:
                bad.append("blind prompt is missing a required line kind: %s" % k)

    # the two JSON payloads, by key
    m = re.search(r"^Evaluation history(?:, including score changes relative to each parent)?: (\[.*\])$",
                  prompt, re.M)
    if not m:
        bad.append("no history payload found")
    else:
        allowed = HISTORY_KEYS_BLIND if blind else HISTORY_KEYS_SCORED
        for rec in json.loads(m.group(1)):
            extra = set(rec) - allowed
            if extra:
                bad.append("history record carries unlisted keys: %s" % sorted(extra))
            if isinstance(rec.get("edit"), dict):
                e = set(rec["edit"]) - EDIT_KEYS
                if e:
                    bad.append("history edit carries unlisted keys: %s" % sorted(e))
            if blind and rec.get("reason") not in ("accept", "reject"):
                bad.append("blind history reason is not a bare accept/reject: %r"
                           % (rec.get("reason"),))
    m = re.search(r"^Rejected proposal attempts in this round: (\[.*\])$", prompt, re.M)
    if m:
        for note in json.loads(m.group(1)):
            extra = set(note) - NOTE_KEYS
            if extra:
                bad.append("retry note carries unlisted keys: %s" % sorted(extra))

    if not blind:
        return bad

    # negative scan, blind arm only. The threshold line is excluded by construction:
    # it is permitted content and its numerals are one or two decimals anyway.
    body = "\n".join(l for l in prompt.split("\n") if not l.startswith("Thresholds: "))
    for n in SCORE_NUMBER.findall(body):
        bad.append("blind prompt carries a score-shaped number: %s" % n)
    for key in BANNED_KEYS:
        # Match a JSON key, not an amino-acid value such as "S".
        if re.search(re.escape(key) + r"\s*:", body):
            bad.append("blind prompt carries a banned key: %s" % key)
    for r in ORIGINAL_REASONS:
        if r in body:
            bad.append("blind prompt carries an original accept-reason string: %s" % r)
    # length_delta is the explicitly permitted edit-geometry key, not a score delta.
    low = body.replace('"length_delta"', '"length_geometry"').lower()
    for w in DIRECTION_WORDS:
        if w in low:
            bad.append("blind prompt carries direction-of-change wording: %r" % w)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", dest="out_json")
    args = ap.parse_args()

    print("=" * 78)
    print("D2 LEAKAGE CHECK ON THE PROMPTS ACTUALLY SENT")
    print("=" * 78)
    print("Each prompt is rebuilt from the run's own records and its sha256 asserted against")
    print("the digest stored in llm_responses.jsonl, so the inspected string is provably the")
    print("one that was sent.  A reconstruction error fails the digest; it cannot pass.")
    print("Thresholds and Target are permitted content; Target is the categorical residual")
    print("leak declared in advance (AUDIT 57.2, 58.1 #5) and is reported as such.")

    out = {"runs": {}}
    total_bad = 0
    for run in args.runs:
        prompts, blind, man = reconstruct(run)
        findings = []
        verified = 0
        for p in prompts:
            bad = check_prompt(p)
            if p["recorded_sha256"] and p["sha256"] == p["recorded_sha256"]:
                verified += 1
            for b in bad:
                findings.append({"seq_id": p["seq_id"], "index": p["index"], "finding": b})
        kinds = Counter()
        for p in prompts:
            kinds.update(classify(p["prompt"])[0])
        block = {
            "arm": "score-blind" if blind else "scored",
            "controller": man.get("model_versions", {}).get("inner_llm_requested"),
            "prompts": len(prompts),
            "digest_verified": verified,
            "digest_unverified": len(prompts) - verified,
            "line_kinds_seen": dict(kinds),
            "findings": findings,
        }
        out["runs"][run] = block
        total_bad += len(findings)
        print("\n%-34s %-11s %-18s prompts %4d  digest-verified %4d  findings %d"
              % (run, block["arm"], block["controller"], len(prompts), verified,
                 len(findings)))
        print("   line kinds present: %s" % dict(kinds))
        for f in findings[:20]:
            print("   FINDING %s#%d: %s" % (f["seq_id"], f["index"], f["finding"]))
        if len(findings) > 20:
            print("   ... %d more" % (len(findings) - 20))

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    unver = sum(b["digest_unverified"] for b in out["runs"].values())
    print("prompts inspected: %d" % sum(b["prompts"] for b in out["runs"].values()))
    print("digest-verified:   %d" % sum(b["digest_verified"] for b in out["runs"].values()))
    print("unverified:        %d" % unver)
    print("findings:          %d" % total_bad)
    ok = total_bad == 0 and unver == 0
    out["clean"] = ok
    print("\n%s" % ("CLEAN: no leakage of the ablated content in any prompt actually sent."
                    if ok else
                    "NOT CLEAN: the ablation is void until every finding above is resolved."))

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, indent=2)
        print("\nwrote %s" % args.out_json)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
