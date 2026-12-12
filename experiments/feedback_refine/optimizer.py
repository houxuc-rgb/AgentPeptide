"""Feedback-driven refinement; experimental method, not the submitted baseline."""
from __future__ import annotations

import json
from dataclasses import dataclass

from experiments.harness import scoring
from experiments.harness.optimizers.agent import AgentRefinement, AgentResult, RecordingProvider, as_trace_edit, diff_edit
from experiments.harness.predictors import PROPERTIES
from tools import mutation


@dataclass(frozen=True)
class FeedbackPolicy:
    max_evaluations: int = 5
    max_proposal_attempts: int = 3
    no_improvement_patience: int = 3
    # #4 score-blind ablation (D2).  The ONLY thing this changes is what the controller is
    # shown; the acceptance rule, the stopping rule, the target choice, the cap, the parser
    # and the retry policy are untouched and still use the predictor.  See
    # build_proposal_prompt for the exhaustive difference.
    score_blind: bool = False

    def __post_init__(self):
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in
               (self.max_evaluations, self.max_proposal_attempts, self.no_improvement_patience)):
            raise ValueError("feedback policy limits must be positive integers")
        if not isinstance(self.score_blind, bool):
            raise ValueError("score_blind must be a bool (it is an arm label, not a level)")


def feasible(scores):
    return scoring.is_feasible(scores["solubility"], scores["nonfouling"], scores["hemolysis"])


def choose_target(scores, cfg):
    # All released predictor outputs are on the same 0..1 scale. This is a
    # transparent heuristic, not a claim that the models are calibrated alike.
    deficits = {"solubility": cfg.sol_min - scores["solubility"],
                "nonfouling": cfg.nf_min - scores["nonfouling"],
                "hemolysis": scores["hemolysis"] - cfg.hem_max}
    failing = scoring.failing_properties(scores["solubility"], scores["nonfouling"], scores["hemolysis"])
    if not failing:
        raise ValueError("cannot choose a target for a feasible sequence")
    return max(failing, key=lambda key: deficits[key])


def accept_candidate(parent, candidate, target):
    if feasible(candidate):
        return True, "feasible"
    before = set(scoring.failing_properties(parent["solubility"], parent["nonfouling"], parent["hemolysis"]))
    after = set(scoring.failing_properties(candidate["solubility"], candidate["nonfouling"], candidate["hemolysis"]))
    if after - before:
        return False, "previously_passing_property_failed"
    improved = (candidate[target] < parent[target] if target == "hemolysis"
                else candidate[target] > parent[target])
    return (True, "target_improved") if improved else (False, "target_not_improved")


#: Fields of a history record that the score-blind controller must NOT see (D2, AUDIT 58.1).
BLINDED_HISTORY_FIELDS = ("scores", "delta")


def visible_history(history, score_blind):
    """What the controller is shown of the evaluation history.

    The recorded history is never modified: this returns a view.  The recorded version
    keeps every field, so the trace, the events and every downstream analysis see exactly
    what the scored arm's records contain.

    Blinding removes ``scores`` and ``delta`` outright, and folds ``reason`` down to the
    bare accept/reject bit -- the original strings (``target_improved``,
    ``target_not_improved``, ``previously_passing_property_failed``) say which way a score
    moved, so they are predictor-derived and cannot stay.  ``accepted`` already carries
    that one permitted bit, which D2 states as "accept or reject and nothing else".
    """
    if not score_blind:
        return history
    out = []
    for rec in history:
        slim = {k: v for k, v in rec.items() if k not in BLINDED_HISTORY_FIELDS}
        slim["reason"] = "accept" if rec["accepted"] else "reject"
        out.append(slim)
    return out


def build_proposal_prompt(seq, scores, target, history, retry_notes, settings, score_blind=False):
    """The one prompt this method sends.  ``score_blind`` selects the ablated arm.

    The two arms differ in EXACTLY the following, and in nothing else:

      * the ``Current scores: ...`` line is absent;
      * each history record loses ``scores`` and ``delta``, and its ``reason`` becomes a
        bare ``accept``/``reject``;
      * the history line's lead-in no longer promises "score changes relative to each
        parent", because that content is gone.  This is a consequence of the removal, not
        an improvement of the prompt: leaving the old wording would announce a field the
        model cannot see.

    Everything else is byte-identical, including the task paragraph, the directional
    sentence, ``Current sequence``, ``Thresholds``, ``Target``, the retry notes and the
    output-format constraint.  ``Thresholds`` and ``Target`` are kept deliberately:
    ``Target`` is the categorical residual leak declared in advance (AUDIT 57.2, 58.1 #5),
    so this ablation tests whether the MAGNITUDES matter, not whether predictor state does.
    """
    head = (
        "You are a peptide refinement proposer. Propose exactly one substitution. "
        "Improve the target property while keeping already passing properties passing. "
        "Hemolysis must decrease; solubility and nonfouling must increase. "
        "Use the actual evaluation history as feedback; never propose an evaluated sequence.\n"
    )
    if score_blind:
        current = f"Current sequence: {seq}\n"
        hist_line = (f"Evaluation history: "
                     f"{json.dumps(visible_history(history, True), sort_keys=True)}\n")
    else:
        current = (f"Current sequence: {seq}\n"
                   f"Current scores: {json.dumps(scores, sort_keys=True)}\n")
        hist_line = (f"Evaluation history, including score changes relative to each parent: "
                     f"{json.dumps(history, sort_keys=True)}\n")
    return (
        head
        + current
        + f"Thresholds: solubility >= {settings.sol_min}; nonfouling >= {settings.nf_min}; "
          f"hemolysis <= {settings.hem_max}\nTarget: {target}\n"
        + hist_line
        + f"Rejected proposal attempts in this round: {json.dumps(retry_notes)}\n"
        + "Use one of A C D E F G H I K L M N P Q R S T V W Y. Position is zero-indexed. "
          'Return only JSON: {"operation":"substitute","position":0,"amino_acid":"A","rationale":"..."}.'
    )


class FeedbackRefinement(AgentRefinement):
    name = "feedback_refinement"

    def __init__(self, cfg, provider=None, events_path=None, *, feedback_policy=None):
        super().__init__(cfg, provider, events_path)
        self.feedback_policy = feedback_policy or FeedbackPolicy()
        if cfg.harness.scoring.predictor != "released" or cfg.harness.scoring.hemolysis_scale != "prob":
            raise ValueError("feedback method requires the released predictor and prob scale")
        if tuple(cfg.policy.edit_types) != ("substitution",):
            raise ValueError("feedback method currently supports substitution only")

    def _feedback_proposal(self, seq, scores, target, history, retry_notes, ctx):
        settings = self._hcfg.scoring
        prompt = build_proposal_prompt(seq, scores, target, history, retry_notes, settings,
                                       score_blind=self.feedback_policy.score_blind)
        resp = self._complete([{"role": "user", "content": prompt}], model=self.cfg.provider.inner_model,
                              max_tokens=self.cfg.provider.inner_max_tokens, call_site="llm_mutate", ctx=ctx)
        try:
            obj = json.loads((resp.text or "").replace("```json", "").replace("```", "").strip())
            if not isinstance(obj, dict) or obj.get("operation") not in ("substitute", "replace"):
                raise ValueError("expected a substitution object")
            edit = mutation.mutate_sequence(seq, "substitute", obj.get("position"), obj.get("amino_acid"))
            child = edit["mutated_sequence"]
            measured = diff_edit(seq, child)
            if measured["edit_class"] != "substitution":
                raise ValueError("proposal must change exactly one residue")
            return child, measured, None
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            return None, None, str(exc)

    def run(self, seq_id, start_seq, ctx):
        if isinstance(self.provider, RecordingProvider):
            self.provider.bind(seq_id)
        tr, policy = ctx.trace, self.feedback_policy
        seq = start_seq.strip().upper()
        evaluated, history = {}, []
        rounds = plateau = 0
        ctx.budget.start()
        try:
            scores = self._evaluate(seq, ctx)
            start_scores = dict(scores)
            evaluated[seq] = dict(scores)
            tr.write(seq_id=seq_id, round=0, step=0, event="evaluate", candidate_seq=seq,
                     properties_evaluated=PROPERTIES, scores=scores)
            stop = "feasible_at_start" if feasible(scores) else None
            while stop is None:
                target = choose_target(scores, self._hcfg.scoring)
                self._event(event="target", seq_id=seq_id, sequence=seq, target=target)
                notes, proposal = [], None
                for attempt in range(1, policy.max_proposal_attempts + 1):
                    child, measured, error = self._feedback_proposal(seq, scores, target, history, notes, ctx)
                    if error:
                        note = {"attempt": attempt, "reason": "invalid", "detail": error}
                    elif child in evaluated:
                        note = {"attempt": attempt, "reason": "revisited", "sequence": child}
                    else:
                        proposal = child, measured
                        break
                    notes.append(note)
                    self._event(event="proposal_retry", seq_id=seq_id, **note)
                if proposal is None:
                    stop = "proposal_attempts_exhausted"
                    break
                child, measured = proposal
                rounds += 1
                edit = as_trace_edit(measured)
                tr.write(seq_id=seq_id, round=rounds, step=rounds, event="propose",
                         parent_seq=seq, candidate_seq=child, edit=edit)
                child_scores = self._evaluate(child, ctx)
                evaluated[child] = dict(child_scores)
                tr.write(seq_id=seq_id, round=rounds, step=rounds, event="evaluate",
                         parent_seq=seq, candidate_seq=child, edit=edit,
                         properties_evaluated=PROPERTIES, scores=child_scores)
                ok, reason = accept_candidate(scores, child_scores, target)
                tr.write(seq_id=seq_id, round=rounds, step=rounds, event="accept" if ok else "reject",
                         parent_seq=seq, candidate_seq=child, edit=edit,
                         properties_evaluated=PROPERTIES, scores=child_scores, accept_reason=reason)
                record = {"parent": seq, "candidate": child, "edit": edit, "target": target,
                          "scores": dict(child_scores), "delta": {k: child_scores[k] - scores[k]
                          for k in ("solubility", "nonfouling", "hemolysis")},
                          "accepted": ok, "reason": reason}
                history.append(record)
                self._event(event="feedback", seq_id=seq_id, **record)
                if ok:
                    seq, scores, plateau = child, dict(child_scores), 0
                else:
                    plateau += 1
                if feasible(scores):
                    stop = "feasible"
                elif rounds >= policy.max_evaluations:
                    stop = "rounds_exhausted"
                elif plateau >= policy.no_improvement_patience:
                    stop = "no_acceptable_progress"
            tr.write(seq_id=seq_id, round=rounds, step=rounds, event="stop", candidate_seq=seq,
                     properties_evaluated=PROPERTIES, scores=scores, stop_reason=stop)
            self._event(event="stop", seq_id=seq_id, stop_reason=stop, sequence=seq)
            return AgentResult(seq_id, start_seq, seq, start_scores, scores, stop, rounds, rounds, list(self._events))
        finally:
            ctx.budget.stop()
