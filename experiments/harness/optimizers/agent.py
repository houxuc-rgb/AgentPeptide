"""LLM-controller refinement as a harness Optimizer --- A RE-IMPLEMENTATION.

READ THIS BEFORE COMPARING ANY NUMBER FROM THIS MODULE TO THE SUBMITTED PAPER
============================================================================
This module is **not** a faithful replica of the loop that produced the
submitted manuscript's numbers, and it is not meant to be.  The acceptance
criterion for it is **record/replay consistency**, not agreement with the
submitted figures.  The reasons are factual, not stylistic:

1. **The submitted conservative and aggressive experiments have no logs.**  Both
   were driven by a Claude Code session with MCP tools; the loop that executed
   them is not in this repository (AUDIT sections 0, 4, 10).  There is nothing to
   diff against.
2. **The controller model version is unrecoverable.**  The archived pilot's
   manifest records ``model_versions = {"controller_llm": "gpt-4o"}`` --- an
   *alias*, not a snapshot.  Which weights that alias resolved to on the run
   date cannot be recovered.
3. **The inner mutation call changed vendor.**  The submitted MCP tool
   ``llm_mutate_sequence`` shells out to the Claude Code CLI
   (``subprocess.run([claude, "-p", prompt])``): no model id, no token counts,
   no snapshot.  This re-implementation routes the inner call through the same
   provider abstraction as the outer call, so the inner mutation *behaviour
   differs from the submitted version*.  This is a further, independent reason
   the submitted numbers cannot be reproduced.  (Note the CLI loop in
   ``server.py`` already used the OpenAI API for the inner call; only the MCP
   tool used the subprocess.)
4. **The hemolysis scale differs by code path.**  The submitted MCP path
   returned *calibrated* hemolysis; the integration line's MCP path returns the
   model's own uncalibrated p (AUDIT sections 30.5, 32.3).  The scale is a
   config axis here and is recorded in the manifest; it is deliberately **not**
   patched over in the tool.

What *is* guaranteed
--------------------
Given a recorded run, replaying it with ``mode="replay"`` substitutes the stored
raw API responses for live calls and must reproduce the run **candidate for
candidate**, with identical sequences, scores, accept/reject decisions and stop
reason.  Replay also verifies that each stored response is consumed at the same
point in the control flow (the prompt hash is asserted), so a replay that
"succeeds" really did retrace the same path.  That is the only correctness
claim this module makes.

Design notes
------------
*One loop, not two.*  ``server.py``'s CLI path delegates here; it keeps only
tool registration and transport.  There is no second copy of the control flow.

*No policy branches.*  There is no ``if condition == "aggressive"`` anywhere.
Policy differences are independent config axes (``AgentPolicy``), and
``conservative`` / ``aggressive`` are just two sets of values for those axes.
The ``rule`` proposer, the ``fixed_priority`` target selection and the
``target_non_regression`` acceptance rule all **delegate to**
``optimizers/aggressive.py`` rather than re-implementing it, so each rule has
exactly one implementation.

*Termination is not re-invented.*  ``harness/termination.py``'s
``TerminationController`` is the only authority on stopping; its five stop
reasons (``feasible_at_start`` / ``feasible`` / ``rounds_exhausted`` /
``no_progress_cycle`` / ``no_progress_plateau``) are used as implemented.

*Edits are measured, never believed.*  Every edit written to the trace is
recomputed from the actual parent/child sequence pair by ``diff_edit()``.  The
model's self-reported edit is recorded separately and, when the two disagree,
the disagreement itself is logged.  This is not hypothetical: 12 such
disagreements are documented across 5 archived runs (AUDIT section 14.2).

*Budget is a hard cap.*  ``BudgetExhausted`` propagates out of ``run()``; it is
not caught and logged.  ``base.Optimizer.run``'s graceful degradation is
deliberately overridden.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .. import scoring
from ..budget import Budget, BudgetExhausted
from ..config import HarnessConfig, load_config
from ..predictors import PROPERTIES, PredictorProxy
from ..trace import TraceWriter
from . import aggressive as rule_engine
from .base import Candidate, Optimizer, RunContext, State

# ---------------------------------------------------------------------------
# Config axes
# ---------------------------------------------------------------------------

#: ESM2 is deliberately NOT a proposer value (correction, user, 2026-11-25).  The ESM2
#: delta-log-likelihood scan is an independent non-LLM baseline METHOD, not a setting of the
#: agent loop, so it belongs with the other non-LLM baselines and is reached through
#: ``tools.mutation.esm2_mutate`` / ``scan_substitute`` -- never from inside this loop.  Mixing
#: the two would make "the agent" and "a baseline we compare the agent against" the same run,
#: which is exactly the confusion Reviewer 1's objection is about.
PROPOSERS = ("llm", "rule")
ACCEPTANCES = ("prompt", "s_strict_increase", "target_non_regression")
TARGET_SELECTIONS = ("llm", "fixed_priority")
#: No "esm2" value here either, for the same reason.  Note the consequence that has to be
#: disclosed: the submitted conservative prompt DECLARED esm2_mutate as its fallback, so the
#: re-implementation's fallback differs from the submitted one.  It cost nothing in practice --
#: across the 5 archived conservative pilots the ESM2 fallback was never once taken (0 calls,
#: AUDIT 32.5) -- but it is a deviation, not a no-op, and is recorded as one.
FALLBACKS = ("stop", "rule", "next_candidate")
EDIT_TYPES = ("substitution", "insertion", "deletion")
PURPOSES = ("debug", "production")

#: proposer_memory --- what the LLM proposer is TOLD about its own earlier candidates.
#:   "none"           the submitted behaviour: each proposal call sees only the current
#:                    sequence, its three scores and the target.  The proposer has no memory,
#:                    so it can and does re-propose a candidate that was already rejected,
#:                    which trips ``revisit_limit = 1`` and ends the run.
#:   "rejected_list"  the prompt additionally lists the candidates already evaluated and not
#:                    accepted for this peptide, and asks for a different one.
#: "none" MUST leave the prompt byte-identical to the submitted one: the four existing runs
#: (conservative_pool_released, luna_rep2, luna_rep3, terra_rep1) are the "none" arm, and a
#: replay of any of them under this code has to reproduce the recorded prompt_sha256.
PROPOSER_MEMORIES = ("none", "rejected_list")

#: Map an edit type to the deterministic operation name in ``tools.mutation``.
_OP_FOR_EDIT = {"substitution": "substitute", "insertion": "insert", "deletion": "delete"}
_EDIT_FOR_OP = {v: k for k, v in _OP_FOR_EDIT.items()}

TARGETS = ("hemolysis", "solubility", "non_fouling")
_TARGET_TO_KEY = {"hemolysis": "hem", "solubility": "sol", "non_fouling": "nf"}


@dataclass(frozen=True)
class AgentPolicy:
    """The policy axes, each independently settable.

    ``conservative`` and ``aggressive`` are nothing but two sets of values for
    these axes.  Deliberately there is no ``condition`` field that code branches
    on: ``label`` is recorded in the manifest and used for nothing else.
    """

    label: str                       # free-text, manifest only; never branched on
    proposer: str                    # llm | rule  (ESM2 is a baseline, not an axis)
    acceptance: str                  # prompt | s_strict_increase | target_non_regression
    target_selection: str            # llm | fixed_priority
    fallback: str                    # stop | rule | next_candidate
    edit_types: Tuple[str, ...]      # subset of EDIT_TYPES, order preserved
    round_budget: int
    # Defaulted, so the four pre-existing agent TOMLs (which do not mention the key) keep
    # loading unchanged and land on the submitted behaviour.  A config that wants the other
    # value states it, and then differs from agent_conservative*.toml by exactly one key.
    proposer_memory: str = "none"    # none | rejected_list

    def validate(self) -> "AgentPolicy":
        if self.proposer not in PROPOSERS:
            raise ValueError(f"proposer must be one of {PROPOSERS}, got {self.proposer!r}")
        if self.acceptance not in ACCEPTANCES:
            raise ValueError(f"acceptance must be one of {ACCEPTANCES}, got {self.acceptance!r}")
        if self.target_selection not in TARGET_SELECTIONS:
            raise ValueError(
                f"target_selection must be one of {TARGET_SELECTIONS}, got {self.target_selection!r}")
        if self.fallback not in FALLBACKS:
            raise ValueError(f"fallback must be one of {FALLBACKS}, got {self.fallback!r}")
        if not self.edit_types:
            raise ValueError("edit_types must list at least one of " + repr(EDIT_TYPES))
        bad = [e for e in self.edit_types if e not in EDIT_TYPES]
        if bad:
            raise ValueError(f"unknown edit_types {bad}; expected a subset of {EDIT_TYPES}")
        if len(set(self.edit_types)) != len(self.edit_types):
            raise ValueError(f"edit_types has duplicates: {self.edit_types}")
        if not isinstance(self.round_budget, int) or isinstance(self.round_budget, bool):
            raise ValueError("round_budget must be an int")
        if self.round_budget < 1:
            raise ValueError(f"round_budget must be >= 1, got {self.round_budget}")
        if self.proposer_memory not in PROPOSER_MEMORIES:
            raise ValueError(
                f"proposer_memory must be one of {PROPOSER_MEMORIES}, got {self.proposer_memory!r}")
        return self

    def as_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label, "proposer": self.proposer, "acceptance": self.acceptance,
            "target_selection": self.target_selection, "fallback": self.fallback,
            "edit_types": list(self.edit_types), "round_budget": self.round_budget,
            "proposer_memory": self.proposer_memory,
        }

    @property
    def allowed_ops(self) -> Tuple[str, ...]:
        return tuple(_OP_FOR_EDIT[e] for e in self.edit_types)


@dataclass(frozen=True)
class ProviderSpec:
    """Which vendor and which model id, for both the outer and the inner call.

    ``model`` / ``inner_model`` are whatever the config says.  Whether the id is
    an immutable dated snapshot or a drifting alias is recorded in
    ``pinned``: an id the provider cannot pin is still usable, but the manifest
    then says so explicitly instead of implying reproducibility it does not
    have.  The authority on what actually ran is ``model_served``, read back
    from the response (see ``requested == served`` below).
    """

    provider: str                    # openai | anthropic
    model: str                       # outer controller
    inner_model: str                 # inner mutation proposer
    temperature: Optional[float]     # None = send no temperature (see temperature_reason)
    inner_max_tokens: int            # the llm_mutate proposal
    decision_max_tokens: int         # target_selection / acceptance: one word of visible output
    pinned: bool                     # True iff both ids are dated, immutable snapshots
    #: Set ONLY for the config value "unsupported": the operator's statement of why the
    #: parameter cannot be sent at all.  It is what separates the two no-temperature cases,
    #: which are not the same fact about a run:
    #:   "provider_default" --- the parameter EXISTS and we chose not to set it, so some
    #:                          vendor default applied and the run had no control over it.
    #:   "unsupported"      --- the parameter does not exist on this API version, so there is
    #:                          no effective value to report and none is invented.
    temperature_reason: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider, "model": self.model, "inner_model": self.inner_model,
            # `temperature_sent` distinguishes "we asked for 0.3" from "the model does not let
            # anyone set it, so whatever its default is applied".  Recording only the number
            # would imply control the run did not have -- the same failure mode as recording a
            # requested model id without the served one.  Some models (the gpt-6 codename
            # family among them) reject any explicit temperature: "Unsupported value:
            # 'temperature' does not support 0.3 with this model. Only the default (1)".
            # A third case appeared with the second vendor and it is NOT the same fact as
            # either of the two above: on the Anthropic Messages API at anthropic-version
            # 2026-10-21 the parameter does not exist at all, so the request cannot carry it
            # and the vendor never rejects anything. `temperature_effective` is then None, not
            # a number: no effective value is published for a parameter that cannot be sent,
            # and inferring one from vendor documentation would be fabricating a value this
            # run never had. `temperature_reason` carries the operator's statement of why.
            "temperature": self.temperature,
            "temperature_sent": self.temperature is not None,
            "temperature_effective": (
                self.temperature if self.temperature is not None
                else None if self.temperature_reason is not None
                else "provider default (not settable for this model)"),
            "temperature_reason": self.temperature_reason,
            "inner_max_tokens": self.inner_max_tokens,
            "decision_max_tokens": self.decision_max_tokens, "model_id_pinned": self.pinned,
        }


@dataclass(frozen=True)
class AgentConfig:
    policy: AgentPolicy
    provider: ProviderSpec
    harness: HarnessConfig
    purpose: str                     # debug | production
    seed: int
    predictor_limit: Optional[int]
    path: str
    file_sha256: str

    def manifest_dict(self) -> Dict[str, Any]:
        d = dict(self.harness.manifest_dict())
        d.update({
            "purpose": self.purpose,
            "policy": self.policy.as_dict(),
            "provider": self.provider.as_dict(),
            "predictor_limit": self.predictor_limit,
            "agent_config_path": self.path,
            "agent_config_sha256": self.file_sha256,
        })
        return d


def _req(d: Dict[str, Any], key: str, typ, where: str):
    if key not in d:
        raise KeyError(f"agent config is missing required key [{where}] {key!r}")
    v = d[key]
    if typ is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"[{where}] {key} must be a number, got {v!r}")
        return float(v)
    if isinstance(v, bool) and typ is not bool:
        raise TypeError(f"[{where}] {key} must be {typ.__name__}, got {v!r}")
    if not isinstance(v, typ):
        raise TypeError(f"[{where}] {key} must be {typ.__name__}, got {v!r}")
    return v


def load_agent_config(path: str | os.PathLike,
                      env: Optional[Dict[str, str]] = None) -> AgentConfig:
    """Load an agent config TOML.

    The agent axes live in their OWN file, pointing at a harness config by
    relative path.  They are deliberately not added to ``harness*.toml``:
    ``PREREGISTRATION.md`` section 2 pins ``harness_released.toml`` by sha256,
    and appending a key there would change that hash and void the pin.  Both
    files' hashes go into the manifest.
    """
    env = os.environ if env is None else env
    p = Path(path)
    raw = p.read_bytes()
    d = tomllib.loads(raw.decode())

    ag = d.get("agent", {})
    purpose = _req(ag, "purpose", str, "agent").strip().lower()
    if purpose not in PURPOSES:
        raise ValueError(f"[agent] purpose must be one of {PURPOSES}, got {purpose!r}")
    seed_env = env.get("AGENTP_SEED")
    seed = int(seed_env) if seed_env not in (None, "") else _req(ag, "seed", int, "agent")
    limit = ag.get("predictor_limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"[agent] predictor_limit must be a positive int or absent, got {limit!r}")

    harness_rel = _req(ag, "harness_config", str, "agent")
    harness_path = (p.parent / harness_rel).resolve()
    harness = load_config(harness_path, env=env)

    po = d.get("policy", {})
    policy = AgentPolicy(
        label=_req(po, "label", str, "policy"),
        proposer=_req(po, "proposer", str, "policy"),
        acceptance=_req(po, "acceptance", str, "policy"),
        target_selection=_req(po, "target_selection", str, "policy"),
        fallback=_req(po, "fallback", str, "policy"),
        edit_types=tuple(_req(po, "edit_types", list, "policy")),
        round_budget=_req(po, "round_budget", int, "policy"),
        # optional, unlike the other axes: absent means the submitted behaviour, so the four
        # pre-existing configs stay valid and stay on "none" without being edited
        proposer_memory=str(po.get("proposer_memory", "none")).strip().lower(),
    ).validate()

    pv = d.get("provider", {})
    # temperature is either a number or the literal "provider_default" (for models that reject
    # an explicit temperature).  Absent is NOT allowed: silence here would hide which of the two
    # situations a run was in.
    # A third legal value, "unsupported", is for an API that has no such parameter: the
    # request cannot carry it, so there is nothing to default to and nothing to be rejected.
    # It REQUIRES `temperature_reason`, because "it cannot be sent" is a claim about a
    # specific API version and the config must state which one -- the code must not guess it,
    # and a reader must not have to.
    raw_temp = pv.get("temperature")
    raw_reason = pv.get("temperature_reason")
    temperature_reason = None
    if isinstance(raw_temp, str):
        mode = raw_temp.strip().lower()
        if mode not in ("provider_default", "unsupported"):
            raise ValueError("[provider] temperature must be a number or one of the strings "
                             f"\"provider_default\" / \"unsupported\", got {raw_temp!r}")
        temperature = None
        if mode == "unsupported":
            if not isinstance(raw_reason, str) or not raw_reason.strip():
                raise ValueError(
                    "[provider] temperature = \"unsupported\" requires a non-empty "
                    "temperature_reason naming the API version that removed the parameter "
                    "(it goes into the manifest as the reason temperature_effective is null)")
            temperature_reason = raw_reason.strip()
    else:
        temperature = _req(pv, "temperature", float, "provider")
    if temperature_reason is None and raw_reason is not None:
        # A reason without "unsupported" would assert in the manifest that the parameter could
        # not be sent while the request carried it (or defaulted). Refuse the contradiction.
        raise ValueError(
            "[provider] temperature_reason is only valid with temperature = \"unsupported\"; "
            f"got temperature={raw_temp!r} with temperature_reason={raw_reason!r}")
    spec = ProviderSpec(
        provider=_req(pv, "name", str, "provider").strip().lower(),
        model=_req(pv, "model", str, "provider").strip(),
        inner_model=_req(pv, "inner_model", str, "provider").strip(),
        temperature=temperature,
        inner_max_tokens=_req(pv, "inner_max_tokens", int, "provider"),
        decision_max_tokens=_req(pv, "decision_max_tokens", int, "provider"),
        pinned=bool(_req(pv, "model_id_pinned", bool, "provider")),
        temperature_reason=temperature_reason,
    )
    if spec.provider not in PROVIDER_REGISTRY:
        raise ValueError(f"[provider] name must be one of {tuple(PROVIDER_REGISTRY)}, "
                         f"got {spec.provider!r}")

    return AgentConfig(policy, spec, harness, purpose, seed, limit,
                       str(p), hashlib.sha256(raw).hexdigest())


# ---------------------------------------------------------------------------
# Provider abstraction (two vendors by design; only OpenAI is wired)
# ---------------------------------------------------------------------------


class ModelIdentityError(RuntimeError):
    """The model that served a request is not the model that was requested."""


@dataclass
class LLMResponse:
    text: str
    model_served: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)


class Provider:
    """Vendor-neutral chat interface.

    Implementations must enforce ``requested == served``: the id echoed back by
    the API is compared with the id that was asked for, and a mismatch raises.
    This is not defensive paranoia --- a silent substitution was observed while
    verifying key access for this work (a request for ``gemini-3.5-flash``
    was served by ``gemini-3.6-flash``).  Recording only the *requested* id
    would have made that manifest a false record.
    """

    name = "base"

    def complete(self, messages: List[Dict[str, Any]], *, model: str, temperature: float,
                 max_tokens: int, seed: Optional[int] = None,
                 tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        raise NotImplementedError

    @staticmethod
    def _check_identity(requested: str, served: Optional[str]) -> str:
        if not served:
            raise ModelIdentityError(
                f"provider returned no model id for request {requested!r}; cannot record what ran")
        if served != requested:
            raise ModelIdentityError(
                f"model identity mismatch: requested {requested!r} but {served!r} served the "
                f"request. The provider substituted a different model; the run is not "
                f"reproducible and is aborted.")
        return served


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self, api_key: Optional[str] = None, client: Any = None):
        if client is not None:
            self._client = client
            return
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is required for provider 'openai'")
        from openai import OpenAI
        self._client = OpenAI(api_key=key)

    def complete(self, messages, *, model, temperature, max_tokens, seed=None, tools=None):
        kw: Dict[str, Any] = {"model": model, "messages": messages,
                              "max_completion_tokens": max_tokens}
        if temperature is not None:
            kw["temperature"] = temperature
        if tools:
            kw["tools"] = tools
        if seed is not None:
            kw["seed"] = seed
        try:
            resp = self._client.chat.completions.create(**kw)
        except Exception as e:
            # Turn the vendor's generic 400 into something that names the config key, because
            # the fix is a config decision (which temperature, or none) and not a code change.
            if temperature is not None and "temperature" in str(e):
                raise RuntimeError(
                    f"model {model!r} rejected temperature={temperature}: {e}\n"
                    "Set [provider] temperature = \"provider_default\" to send none, or choose "
                    "a model that allows an explicit temperature. Note that a model which "
                    "forbids it also removes temperature as an experimental control, which the "
                    "replicate-run analysis depends on (llm_logging.TEMPERATURE_RATIONALE)."
                ) from e
            raise
        raw = resp.model_dump() if hasattr(resp, "model_dump") else json.loads(json.dumps(resp, default=str))
        return _response_from_openai_raw(raw, requested=model)


def _is_anthropic_api_error(e: BaseException) -> bool:
    """True iff ``e`` came back from the API, not from the client.

    The SDK is imported lazily (it is an optional dependency for anyone running only the
    OpenAI arm), and the import is inside the function so that an environment without it
    reports "not an API error" rather than masking the original exception with an ImportError.
    """
    try:
        import anthropic
    except Exception:                                   # SDK absent: it cannot be its error
        return False
    return isinstance(e, getattr(anthropic, "APIError", ()))


class AnthropicProvider(Provider):
    """The second controller vendor, for the cross-model comparison (T12).

    Wired alongside ``OpenAIProvider`` at the same seam, so no call site
    changes: both return an ``LLMResponse`` and the response text goes to the
    SAME parser in the caller.  No Anthropic-specific parsing, no tolerance for
    output-format differences, no retry of a parse failure --- a format
    difference between the two vendors is a RESULT of the comparison, and
    anything that papered over it here would delete that result.

    Four vendor differences this class absorbs, and nothing else:

    1. ``system`` is a top-level request parameter, not ``messages[0]``.  A
       system turn is hoisted (never concatenated into a user turn: that would
       silently change the prompt and so change the experiment).  As of this
       commit NO call site in the repo sends a system turn, so the hoist is
       unexercised; it raises rather than guess if system turns are interleaved.
    2. ``max_tokens`` is required by this API.  It is already required by
       ``ProviderSpec`` (``inner_max_tokens`` / ``decision_max_tokens``), so
       there is nothing to default.  A response that hits the cap is a
       TRUNCATED proposal, not a sample: ``finish_reason`` carries the vendor's
       own ``stop_reason`` through so it can be counted from the recording.
    3. Token field names differ (``input_tokens`` / ``output_tokens``).  They
       are mapped onto the SAME ``LLMResponse`` fields the OpenAI path fills,
       so one cost table covers both vendors.  See the note in
       ``_response_from_anthropic_raw`` on what the two vendors mean by the
       input count --- the names match, the definitions do not quite.
    4. Thinking is on by default on this model family and cannot be disabled;
       its blocks are returned alongside the text and are dropped here.  Only
       ``type == "text"`` blocks become ``LLMResponse.text``.

    No application-level retry is added.  The SDK's transport retries
    (connection errors, 429, >=5xx) are left at their default because they
    resolve WITHIN one ``complete()`` call and so still emit exactly one
    ``llm_call`` event: the positional attribution of events to peptides,
    which has no ``seq_id`` to fall back on, stays exact.  A retry loop around
    ``complete()`` would break that and is deliberately absent.
    """

    name = "anthropic"
    API_VERSION = "2023-06-01"

    def __init__(self, api_key: Optional[str] = None, client: Any = None):
        # Counted, not raised on: a refusal or a truncation is one unusable sample, and
        # aborting 73 peptides over it would lose the other 72.  Both are also recoverable
        # from the recording (raw payloads are stored verbatim), so these are a convenience.
        self.truncated = 0
        self.refusals = 0
        if client is not None:
            self._client = client
            return
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for provider 'anthropic'")
        import anthropic
        self._client = anthropic.Anthropic(api_key=key)

    @staticmethod
    def _split_system(messages: Sequence[Dict[str, Any]]):
        """-> (system_or_None, non_system_messages).

        Hoists leading system turns to the top-level parameter.  Raises on an
        interleaved one: flattening that into a prefix would reorder the prompt,
        and a reordered prompt is a different prompt.
        """
        sys_parts, rest = [], []
        for m in messages:
            if m.get("role") == "system":
                if rest:
                    raise ValueError(
                        "anthropic: a system message appears after a non-system message. "
                        "Anthropic takes `system` as a single top-level parameter, so honouring "
                        "this would require reordering the prompt. Restructure the call site "
                        "instead of letting the provider silently change the prompt.")
                sys_parts.append(m.get("content") or "")
            else:
                rest.append(m)
        return ("\n\n".join(p for p in sys_parts if p) or None), rest

    def complete(self, messages, *, model, temperature, max_tokens, seed=None, tools=None):
        system, convo = self._split_system(messages)
        kw: Dict[str, Any] = {"model": model, "messages": convo, "max_tokens": max_tokens}
        if system is not None:
            kw["system"] = system
        if temperature is not None:
            kw["temperature"] = temperature
        if tools:
            kw["tools"] = tools
        # `seed` is accepted by the signature for interface parity and deliberately NOT sent:
        # this API has no seed parameter.  Dropping it silently would misrepresent the run as
        # seeded, so the manifest's `seed_forwarded_to_api` is what must be read with this
        # provider -- see the note in the Claude config.
        try:
            resp = self._client.messages.create(**kw)
        except Exception as e:
            # ONLY a real API error may be reported as a vendor rejection.  The earlier
            # `"temperature" in str(e)` test also caught client-side failures: when the SDK
            # dropped `temperature` from `Messages.create()` (anthropic 2.14.0 /
            # anthropic-version 2026-10-21), the resulting TypeError -- raised before any
            # request was sent -- was re-labelled "model 'claude-sonnet-5-5' rejected
            # temperature=1.0" and that false statement went into the run record.  A parameter
            # the client cannot even pass is not a model behaviour, and must never be recorded
            # as one.  Anything that is not an APIError is re-raised untouched.
            if _is_anthropic_api_error(e) and temperature is not None \
                    and "temperature" in str(e).lower():
                raise RuntimeError(
                    f"model {model!r} rejected temperature={temperature}: {e}\n"
                    "Set [provider] temperature = \"provider_default\" to send none, or choose "
                    "a model that allows an explicit temperature."
                ) from e
            raise
        raw = resp.model_dump(mode="json") if hasattr(resp, "model_dump") else \
            json.loads(json.dumps(resp, default=str))
        out = _response_from_anthropic_raw(raw, requested=model)
        if out.finish_reason == "max_tokens":
            self.truncated += 1
        elif out.finish_reason == "refusal":
            self.refusals += 1
        return out


PROVIDER_REGISTRY: Dict[str, Callable[..., Provider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
}


def _response_from_openai_raw(raw: Dict[str, Any], *, requested: str) -> LLMResponse:
    """Build an ``LLMResponse`` from a raw OpenAI payload (live or replayed).

    Used by both the live provider and the replayer so that a replayed response
    goes through exactly the same parsing --- including the identity check --- as
    a live one.
    """
    served = Provider._check_identity(requested, raw.get("model"))
    choice = (raw.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = raw.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    calls = []
    for tc in (msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        calls.append({"id": tc.get("id"), "name": fn.get("name"),
                      "arguments": fn.get("arguments") or "{}"})
    return LLMResponse(
        text=(msg.get("content") or ""),
        model_served=served,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cached_tokens=int(details.get("cached_tokens") or 0),
        tool_calls=calls,
        finish_reason=choice.get("finish_reason"),
        raw=raw,
    )


def _response_from_anthropic_raw(raw: Dict[str, Any], *, requested: str) -> LLMResponse:
    """Build an ``LLMResponse`` from a raw Anthropic Messages payload.

    Field mapping onto the vendor-neutral record, deliberately reusing the
    OpenAI path's field NAMES so one cost table covers both vendors:

    ======================  ==========================
    ``LLMResponse``         Anthropic payload
    ======================  ==========================
    ``prompt_tokens``       ``usage.input_tokens``
    ``completion_tokens``   ``usage.output_tokens``
    ``cached_tokens``       ``usage.cache_read_input_tokens``
    ``finish_reason``       ``stop_reason``
    ``model_served``        ``model``
    ======================  ==========================

    One definitional caveat that the matching names hide, and which matters
    only if caching is ever switched on: OpenAI's ``prompt_tokens`` is the
    TOTAL input including the cached part (``cached_tokens`` is a subset of
    it), while Anthropic's ``input_tokens`` EXCLUDES the cached part, which is
    reported separately.  So ``prompt_tokens + cached_tokens`` double-counts on
    one vendor and is the true total on the other.  No call site sends
    ``cache_control``, so both cached counts are 0 and the two columns are
    comparable as they stand; if caching is ever enabled, this is the line to
    read before comparing input-token columns across vendors.

    ``thinking`` blocks are dropped: on this model family thinking is on by
    default and cannot be disabled, and its tokens are already inside
    ``output_tokens``, so the cost is recorded even though the text is not.
    """
    served = Provider._check_identity(requested, raw.get("model"))
    usage = raw.get("usage") or {}
    texts, calls = [], []
    for block in (raw.get("content") or []):
        btype = block.get("type")
        if btype == "text":
            texts.append(block.get("text") or "")
        elif btype == "tool_use":
            # `arguments` as a JSON STRING, matching the OpenAI path, so a caller that
            # reads tool_calls does not have to know which vendor produced them.
            calls.append({"id": block.get("id"), "name": block.get("name"),
                          "arguments": json.dumps(block.get("input") or {}, sort_keys=True)})
    return LLMResponse(
        text="".join(texts),
        model_served=served,
        prompt_tokens=int(usage.get("input_tokens") or 0),
        completion_tokens=int(usage.get("output_tokens") or 0),
        cached_tokens=int(usage.get("cache_read_input_tokens") or 0),
        tool_calls=calls,
        finish_reason=raw.get("stop_reason"),
        raw=raw,
    )


def _response_from_raw(raw: Dict[str, Any], *, requested: str) -> LLMResponse:
    """Dispatch a stored payload to the parser for the vendor that produced it.

    Needed because a recording outlives the process that made it: replaying an
    Anthropic payload through the OpenAI parser would not fail, it would
    succeed and return empty text with zero tokens.  Dispatch is on the
    payload's OWN shape, never on the active config, so a recording is read as
    what it is.  An unrecognised shape raises rather than defaulting --- same
    rule as the checkpoint-layout branch in ``predictors.py``.
    """
    if "choices" in raw:
        return _response_from_openai_raw(raw, requested=requested)
    if raw.get("type") == "message" and "content" in raw:
        return _response_from_anthropic_raw(raw, requested=requested)
    raise ReplayMismatch(
        f"unrecognised recorded response shape; top-level keys {sorted(raw)!r}. Expected an "
        "OpenAI payload ('choices') or an Anthropic Messages payload (type='message'). "
        "Do not add a default: a mis-dispatched payload parses to empty text and zero tokens "
        "instead of failing.")


# ---------------------------------------------------------------------------
# Record / replay
# ---------------------------------------------------------------------------

RECORD_FILENAME = "llm_responses.jsonl"


def _prompt_digest(messages: Sequence[Dict[str, Any]]) -> str:
    blob = json.dumps(messages, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class ReplayMismatch(RuntimeError):
    """Replay reached a call that does not match what was recorded."""


class RecordingProvider(Provider):
    """Wraps a provider to record every raw response, or to replay stored ones.

    The record key is ``(seq_id, call_site, nth call for that pair)`` --- derived
    purely from control-flow position, never from the response, so it is
    reproducible.  On replay the stored prompt digest is asserted against the
    prompt actually built: that is what makes a successful replay evidence that
    the same path was retraced, rather than merely that enough responses were
    available.  A missing or mismatched entry raises; it never silently falls
    back to a live call.
    """

    def __init__(self, inner: Optional[Provider], record_path: Path | str, *, mode: str):
        if mode not in ("record", "replay"):
            raise ValueError(f"mode must be 'record' or 'replay', got {mode!r}")
        self.name = f"{mode}:{inner.name if inner else 'stored'}"
        self.mode = mode
        self._inner = inner
        self.path = Path(record_path)
        self._counter: Dict[Tuple[str, str], int] = {}
        self._store: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self.seq_id: Optional[str] = None
        if mode == "record":
            # Opened lazily, on the first write: merely constructing a recorder must not
            # create the file, or it would look like pre-existing run output to
            # assert_run_dir_fresh (and leave a stray empty file behind on an aborted run).
            self._fh = None
        else:
            self._fh = None
            if not self.path.exists():
                raise ReplayMismatch(f"no recording to replay at {self.path}")
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    self._store[(rec["seq_id"], rec["call_site"], int(rec["index"]))] = rec

    def bind(self, seq_id: str) -> None:
        """Scope subsequent calls to one sequence; resets the per-sequence counters."""
        self.seq_id = seq_id

    def _next_index(self, call_site: str) -> int:
        key = (self.seq_id or "", call_site)
        n = self._counter.get(key, 0)
        self._counter[key] = n + 1
        return n

    def complete(self, messages, *, model, temperature, max_tokens, seed=None, tools=None,
                 call_site: str = "agent_loop"):
        idx = self._next_index(call_site)
        key = (self.seq_id or "", call_site, idx)
        digest = _prompt_digest(messages)
        if self.mode == "replay":
            rec = self._store.get(key)
            if rec is None:
                raise ReplayMismatch(
                    f"replay has no recorded response for {key}; the replayed control flow "
                    f"diverged from the recorded one (or the recording is incomplete)")
            if rec.get("prompt_sha256") != digest:
                raise ReplayMismatch(
                    f"replay prompt mismatch at {key}: the prompt built now does not match the "
                    f"one recorded, so this is not the same control flow. "
                    f"recorded={rec.get('prompt_sha256')[:16]}… now={digest[:16]}…")
            if rec.get("model_requested") != model:
                raise ReplayMismatch(
                    f"replay model mismatch at {key}: recorded request was "
                    f"{rec.get('model_requested')!r}, now {model!r}")
            return _response_from_raw(rec["raw"], requested=model)

        resp = self._inner.complete(messages, model=model, temperature=temperature,
                                    max_tokens=max_tokens, seed=seed, tools=tools)
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")
        self._fh.write(json.dumps({
            "seq_id": self.seq_id, "call_site": call_site, "index": idx,
            "model_requested": model, "model_served": resp.model_served,
            "temperature": temperature, "max_tokens": max_tokens, "seed": seed,
            "prompt_sha256": digest,
            "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens,
            "cached_tokens": resp.cached_tokens,
            "raw": resp.raw,
        }, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()
        return resp

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# ---------------------------------------------------------------------------
# Actual-diff edit measurement (EXPERIMENTS.md section 3; AUDIT section 14.2)
# ---------------------------------------------------------------------------


def diff_edit(parent: str, child: str) -> Dict[str, Any]:
    """Classify the edit from ``parent`` to ``child`` by comparing the SEQUENCES.

    Never trusts a model's self-reported edit: 12 disagreements between the
    reported edit and the returned sequence are documented across 5 archived
    runs (AUDIT section 14.2), and length / edit statistics computed from the
    self-report would therefore be wrong.

    Returns a dict with ``edit_class`` always set:
      * ``substitution`` / ``insertion`` / ``deletion`` --- a single-residue edit,
        with ``position``, ``from``, ``to`` and the length fields.
      * ``none``  --- the sequences are identical.
      * ``multi`` --- anything else (several residues, or an indel that is not a
        clean single-residue shift).  ``multi`` and ``none`` are not valid trace
        edit types, so ``as_trace_edit()`` returns ``None`` for them and the
        detail is logged to the side-channel instead.
    """
    p, c = parent.strip().upper(), child.strip().upper()
    out: Dict[str, Any] = {
        "length_before": len(p), "length_after": len(c), "length_delta": len(c) - len(p),
    }
    if p == c:
        return {**out, "edit_class": "none", "position": None, "from": None, "to": None}

    if len(p) == len(c):
        diffs = [i for i, (a, b) in enumerate(zip(p, c)) if a != b]
        if len(diffs) == 1:
            i = diffs[0]
            return {**out, "edit_class": "substitution", "position": i, "from": p[i], "to": c[i],
                    "n_positions_changed": 1}
        return {**out, "edit_class": "multi", "position": diffs[0] if diffs else None,
                "from": None, "to": None, "n_positions_changed": len(diffs)}

    if len(c) == len(p) + 1:
        for i in range(len(c)):
            if c[:i] + c[i + 1:] == p:
                return {**out, "edit_class": "insertion", "position": i, "from": None, "to": c[i]}
        return {**out, "edit_class": "multi", "position": None, "from": None, "to": None}

    if len(c) == len(p) - 1:
        for i in range(len(p)):
            if p[:i] + p[i + 1:] == c:
                return {**out, "edit_class": "deletion", "position": i, "from": p[i], "to": None}
        return {**out, "edit_class": "multi", "position": None, "from": None, "to": None}

    return {**out, "edit_class": "multi", "position": None, "from": None, "to": None}


def as_trace_edit(d: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The schema-valid ``edit`` object for ``trace.py``, or None if not single-residue.

    ``trace.validate_event`` requires ``type`` to be one of the three edit types
    and ``position`` / ``from`` / ``to`` to be present; the length fields ride
    along as extra keys, which the validator permits.
    """
    cls = d.get("edit_class")
    if cls not in EDIT_TYPES:
        return None
    return {"type": cls, "position": d["position"], "from": d["from"], "to": d["to"],
            "length_before": d["length_before"], "length_after": d["length_after"],
            "length_delta": d["length_delta"]}


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def install_determinism(seed: int) -> Dict[str, Any]:
    """Seed every source of randomness and record what was actually achieved.

    Returns a dict for the manifest.  ``torch.use_deterministic_algorithms`` is
    attempted and the outcome recorded either way: claiming determinism that the
    installed build cannot provide would be worse than recording the failure.
    """
    if seed is None or isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an explicit int (CLAUDE.md constraint 3)")
    info: Dict[str, Any] = {"seed": seed, "python_random": True, "numpy": True}
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception as e:                                   # pragma: no cover
        info["numpy"] = f"unavailable: {e!r}"
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        info["torch_manual_seed"] = True
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True)
            info["torch_deterministic_algorithms"] = True
        except Exception as e:
            info["torch_deterministic_algorithms"] = f"refused: {e!r}"
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            info["cudnn_deterministic"] = True
        except Exception as e:                               # pragma: no cover
            info["cudnn_deterministic"] = f"unavailable: {e!r}"
    except Exception as e:
        info["torch"] = f"unavailable: {e!r}"
    return info


# ---------------------------------------------------------------------------
# Cost-table eligibility (requirement: predictor must be 'released')
# ---------------------------------------------------------------------------


class HarnessConfigMismatch(RuntimeError):
    """The process-wide harness config is not the one this agent config names."""


def assert_harness_config_active(cfg: AgentConfig) -> None:
    """Refuse to run unless ``scoring`` was loaded from the harness config this run names.

    This is the single most dangerous mismatch in the whole module, so it fails loudly
    instead of being papered over.  ``scoring.CONFIG`` and ``predictors._CFG`` are read ONCE,
    at import, from the process-wide ``AGENTP_HARNESS_CONFIG``; the agent config, by contrast,
    names its harness config by path.  When the two disagree, every number is computed with
    one predictor and one set of thresholds while the manifest faithfully records the *other*:
    an ``agent_conservative.toml`` run launched without the environment variable scores with
    the self-trained model on calibrated thresholds and then writes
    ``predictor: released, hemolysis_scale: prob``.  Nothing downstream could detect that.

    ``scoring`` cannot be re-pointed from here --- it is imported before this code runs, and it
    is not ours to change --- so the only safe behaviour is to stop and tell the operator to
    set the variable before launch, which is how every other entry point in the repo does it
    (``AGENTP_HARNESS_CONFIG=<file>``; see PREREGISTRATION.md section 2).
    """
    active = getattr(scoring, "CONFIG", None)
    if active is None:                                       # pragma: no cover
        raise HarnessConfigMismatch("scoring.CONFIG is missing; cannot verify the harness config")
    if active.file_sha256 == cfg.harness.file_sha256:
        return
    raise HarnessConfigMismatch(
        "harness config mismatch: this agent config names\n"
        f"    {cfg.harness.path}\n"
        f"    (sha256 {cfg.harness.file_sha256[:16]}..., predictor "
        f"{cfg.harness.scoring.predictor!r}, scale {cfg.harness.scoring.hemolysis_scale!r})\n"
        "but `scoring` was loaded from\n"
        f"    {active.path}\n"
        f"    (sha256 {active.file_sha256[:16]}..., predictor "
        f"{active.scoring.predictor!r}, scale {active.scoring.hemolysis_scale!r}).\n"
        "Scores, thresholds and feasibility would come from the second while the manifest "
        "recorded the first. Set the process-wide variable before launching:\n"
        f"    AGENTP_HARNESS_CONFIG={cfg.harness.path}"
    )


class PredictorBackendError(RuntimeError):
    """A run whose predictor backend disqualifies it from a budget comparison."""


def assert_cost_table_eligible(manifest: Dict[str, Any]) -> None:
    """Raise unless this run may enter the cost table / budget-matched comparison.

    Only ``predictor == "released"`` qualifies.  The reason is mechanical, not a
    preference: on the ``ours`` MCP tool path the predictions bypass
    ``PredictorProxy``, so there is neither a cache nor a call count, and
    ``predictor_calls`` --- the single budget-matching quantity (EXPERIMENTS.md
    section 2.2) --- is not measured at all.  Comparing such a run against a
    budget-matched baseline would compare a number that was never collected.
    """
    cfg = manifest.get("config") or {}
    predictor = cfg.get("predictor")
    if predictor is None:
        raise PredictorBackendError(
            "manifest records no `predictor`: the run cannot enter the cost table or any "
            "budget-matched comparison (CLAUDE.md constraint 1; AUDIT section 30.8-1)")
    if predictor != "released":
        raise PredictorBackendError(
            f"predictor is {predictor!r}, not 'released': this run must not enter the cost table "
            f"or a budget-matching comparison. Only the 'released' path routes every prediction "
            f"through PredictorProxy, so only there is `predictor_calls` actually counted.")


# ---------------------------------------------------------------------------
# The optimizer
# ---------------------------------------------------------------------------

_INNER_PROMPT = """You are an expert peptide chemist. Propose exactly ONE edit to \
improve the target property while preserving the others as much as possible.

Sequence: {seq}
Current scores (hemolysis scale: {scale}):
  - Hemolysis p_positive: {hem:.4f}   (want <= {hem_max:.4f}; lower = less hemolytic)
  - Solubility p_positive: {sol:.4f}  (want >= {sol_min:.4f}; higher = more soluble)
  - Non-fouling p_positive: {nf:.4f}  (want >= {nf_min:.4f}; higher = more non-fouling)

Target property to improve: {target}

Rules:
- Propose exactly ONE edit.
- Allowed operations: {ops}.
- Use only standard amino acids: A C D E F G H I K L M N P Q R S T V W Y.
- `position` is 0-indexed. For `insert`, the residue goes BEFORE `position`, and
  `position` may equal {length} to append at the C-terminus.
- `amino_acid` is required for substitute and insert; omit it for delete.

Respond with ONLY a JSON object, nothing else:
{{"operation": "<one of {ops}>", "position": <int>, "amino_acid": "<residue or null>", \
"rationale": "<brief reason>"}}"""

#: Inserted into _INNER_PROMPT only when policy.proposer_memory == "rejected_list".  With
#: "none" the prompt string is untouched; tests/test_proposer_memory.py pins the base
#: template's sha256 and asserts that "none" still rebuilds a byte-identical prompt on the
#: round after a rejection (the defect this axis fixes, kept intact in the baseline arm).
#: Placed immediately before the response-format line so the JSON contract stays last.
_REJECTED_BLOCK = """- These candidates were already evaluated for this peptide and were NOT
  accepted. Do NOT propose any of them again; propose a different edit:
{rejected_lines}
"""


@dataclass
class AgentResult:
    seq_id: str
    start_seq: str
    final_seq: str
    start_scores: Dict[str, float]
    final_scores: Dict[str, float]
    stop_reason: str
    rounds: int
    n_candidates: int
    events: List[Dict[str, Any]] = field(default_factory=list)


class AgentRefinement(Optimizer):
    """The refinement loop, driven by independent policy axes.

    ``run()`` deliberately does **not** reuse ``base.Optimizer.run``: that driver
    catches ``BudgetExhausted`` and returns the best-so-far, whereas a budget
    overrun here must abort the run (hard cap).
    """

    name = "agent"

    def __init__(self, cfg: AgentConfig, provider: Optional[Provider] = None,
                 events_path: Optional[Path | str] = None):
        self.cfg = cfg
        self.policy = cfg.policy
        self.provider = provider
        self.events_path = Path(events_path) if events_path else None
        # round_budget is its own axis: rebuild the harness termination config so that
        # TerminationController (the ONE implementation) enforces it, without a branch here.
        term = replace(cfg.harness.termination,
                       max_rounds_conservative=cfg.policy.round_budget,
                       max_rounds_aggressive=cfg.policy.round_budget)
        self._hcfg = replace(cfg.harness, termination=term)
        self._events: List[Dict[str, Any]] = []

    # -- side-channel log ---------------------------------------------------

    def _event(self, **rec: Any) -> None:
        """Log what the strict trace schema cannot hold (self-reports, multi-edits,
        provider calls, target choices).  The canonical trace stays schema-valid."""
        self._events.append(rec)
        if self.events_path is not None:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    # -- LLM plumbing -------------------------------------------------------

    def _complete(self, messages, *, model, max_tokens, call_site, ctx: RunContext,
                  tools=None) -> LLMResponse:
        if self.provider is None:
            raise RuntimeError("no provider configured: proposer 'llm' and target_selection "
                               "'llm' both require one")
        kw: Dict[str, Any] = {}
        if isinstance(self.provider, RecordingProvider):
            kw["call_site"] = call_site
        resp = self.provider.complete(
            messages, model=model, temperature=self.cfg.provider.temperature,
            max_tokens=max_tokens, seed=self.cfg.seed, tools=tools, **kw)
        ctx.budget.record_llm(resp.prompt_tokens, resp.completion_tokens, resp.cached_tokens)
        self._event(event="llm_call", call_site=call_site, model_requested=model,
                    model_served=resp.model_served, prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens, cached_tokens=resp.cached_tokens,
                    llm_calls_cumulative=ctx.budget.llm_calls)
        return resp

    # -- axis: target_selection --------------------------------------------

    def _choose_target(self, sc: Dict[str, float], seq: str, ctx: RunContext) -> str:
        sol, nf, hem = sc["solubility"], sc["nonfouling"], sc["hemolysis"]
        if self.policy.target_selection == "fixed_priority":
            # the ONE implementation of this rule lives in optimizers/aggressive.py
            t = rule_engine.choose_target(sol, nf, hem)
            self._event(event="target", source="fixed_priority", target=t)
            return t
        prompt = (
            f"Peptide {seq}. Scores: solubility {sol:.4f} (want >= "
            f"{self._hcfg.scoring.sol_min:.4f}), non_fouling {nf:.4f} (want >= "
            f"{self._hcfg.scoring.nf_min:.4f}), hemolysis {hem:.4f} (want <= "
            f"{self._hcfg.scoring.hem_max:.4f}).\n"
            f"Which ONE property should be improved next? Answer with exactly one of: "
            f"{', '.join(TARGETS)}. No other text.")
        resp = self._complete([{"role": "user", "content": prompt}],
                              model=self.cfg.provider.model,
                              max_tokens=self.cfg.provider.decision_max_tokens,
                              call_site="target_selection", ctx=ctx)
        said = (resp.text or "").strip().lower()
        for t in TARGETS:
            if t in said:
                self._event(event="target", source="llm", target=t, raw=said)
                return t
        fallback = rule_engine.choose_target(sol, nf, hem)
        self._event(event="target", source="llm_unparseable_fell_back_to_fixed_priority",
                    target=fallback, raw=said)
        return fallback

    # -- axis: proposer -----------------------------------------------------

    def _propose_llm(self, seq: str, sc: Dict[str, float], target: str,
                     ctx: RunContext, tried: Optional[set] = None,
                     rejected: Optional[Sequence[str]] = None
                     ) -> Optional[Tuple[str, Dict[str, Any]]]:
        from tools import mutation
        ops = ", ".join(self.policy.allowed_ops)
        template = _INNER_PROMPT
        shown: List[str] = []
        if self.policy.proposer_memory == "rejected_list":
            # Everything already evaluated for this peptide and not currently the parent:
            # the candidates the acceptance axis refused, plus any ancestor that a later
            # accept superseded.  `rejected` comes first and in refusal order (oldest first)
            # because that is the axis's namesake and the case that trips revisit_limit in
            # 258 of the 259 observed no_progress_cycle runs; the remainder of `tried` is
            # appended in sorted order so the list is deterministic.  The union is used
            # rather than `rejected` alone so that a sequence, once shown, is never
            # un-shown as the run proceeds (the 259th case, sol_63, is an ancestor revisit).
            src = list(rejected or ()) + sorted(tried or ())
            seen = set()
            for s in src:
                if s != seq and s not in seen:
                    seen.add(s)
                    shown.append(s)
            if shown:
                anchor = "\nRespond with ONLY a JSON object, nothing else:"
                lines = "\n".join(f"    {s}" for s in shown)
                template = _INNER_PROMPT.replace(
                    anchor, "\n" + _REJECTED_BLOCK.format(rejected_lines=lines) + anchor, 1)
        prompt = template.format(
            seq=seq, scale=self._hcfg.scoring.hemolysis_scale,
            hem=sc["hemolysis"], sol=sc["solubility"], nf=sc["nonfouling"],
            hem_max=self._hcfg.scoring.hem_max, sol_min=self._hcfg.scoring.sol_min,
            nf_min=self._hcfg.scoring.nf_min, target=target, ops=ops, length=len(seq))
        if shown:
            self._event(event="proposer_memory", n_rejected_shown=len(shown), shown=shown)
        resp = self._complete([{"role": "user", "content": prompt}],
                              model=self.cfg.provider.inner_model,
                              max_tokens=self.cfg.provider.inner_max_tokens,
                              call_site="llm_mutate", ctx=ctx)
        text = (resp.text or "").replace("```json", "").replace("```", "").strip()
        try:
            said = json.loads(text)
        except Exception:
            self._event(event="proposal_rejected", reason="unparseable_json",
                        proposer="llm", raw=text[:400])
            return None
        op = str(said.get("operation", "")).strip().lower()
        if op == "replace":
            op = "substitute"
        if op not in self.policy.allowed_ops:
            self._event(event="proposal_rejected", reason="operation_not_allowed",
                        proposer="llm", operation=op, allowed=list(self.policy.allowed_ops),
                        self_report=said)
            return None
        try:
            edit = mutation.mutate_sequence(seq, op, said.get("position"),
                                            said.get("amino_acid"))
        except ValueError as e:
            # invalid proposal: NOT silently accepted -- it goes to the fallback axis
            self._event(event="proposal_rejected", reason="invalid_edit", proposer="llm",
                        error=str(e), self_report=said)
            return None
        child = edit["mutated_sequence"]
        measured = diff_edit(seq, child)
        if measured["edit_class"] != _EDIT_FOR_OP[op]:
            # the applied operation and the measured diff disagree -- record it
            self._event(event="self_report_mismatch", proposer="llm", parent=seq, child=child,
                        reported_operation=op, measured=measured, self_report=said)
        return child, {"self_report": said, "measured": measured, "rationale": said.get("rationale")}

    def _propose_rule(self, seq: str, target: str,
                      tried: set) -> Optional[Tuple[str, Dict[str, Any]]]:
        # the ONE implementation of the priority table lives in optimizers/aggressive.py
        pick = rule_engine.propose(seq, target, tried)
        if pick is None:
            return None
        child, op, pos, aa = pick[0], pick[1], pick[2], pick[3]
        if _EDIT_FOR_OP.get(op) not in self.policy.edit_types:
            self._event(event="proposal_rejected", reason="operation_not_allowed",
                        proposer="rule", operation=op, allowed=list(self.policy.edit_types))
            return None
        return child, {"self_report": {"operation": op, "position": pos, "amino_acid": aa},
                       "measured": diff_edit(seq, child)}

    def _propose_once(self, seq: str, sc: Dict[str, float], target: str, tried: set,
                      ctx: RunContext, proposer: Optional[str] = None,
                      rejected: Optional[Sequence[str]] = None):
        p = proposer or self.policy.proposer
        if p == "llm":
            return self._propose_llm(seq, sc, target, ctx, tried=tried, rejected=rejected)
        return self._propose_rule(seq, target, tried)

    # -- axis: acceptance ---------------------------------------------------

    def _accept(self, parent_sc: Dict[str, float], cand_sc: Dict[str, float],
                target: str, child: str, measured: Dict[str, Any],
                ctx: RunContext) -> Tuple[bool, str]:
        rule = self.policy.acceptance
        if rule == "s_strict_increase":
            ok = cand_sc["S"] > parent_sc["S"]
            return ok, "S_improved" if ok else "S_not_improved"
        if rule == "target_non_regression":
            # the ONE implementation of this rule lives in optimizers/aggressive.py.
            # It takes the full-name score keys (solubility / nonfouling / hemolysis), i.e.
            # exactly what scoring.score_record produces -- pass them through unchanged.
            return rule_engine.accept(parent_sc, cand_sc)
        # rule == "prompt": the controller model judges
        prompt = (
            f"Parent {parent_sc['S']:.6f} -> candidate {cand_sc['S']:.6f} (composite S, higher is "
            f"better). Target property was {target}.\n"
            f"Parent:    solubility {parent_sc['solubility']:.4f}, non_fouling "
            f"{parent_sc['nonfouling']:.4f}, hemolysis {parent_sc['hemolysis']:.4f}\n"
            f"Candidate: solubility {cand_sc['solubility']:.4f}, non_fouling "
            f"{cand_sc['nonfouling']:.4f}, hemolysis {cand_sc['hemolysis']:.4f}\n"
            f"Accept this candidate as the new best? Answer exactly ACCEPT or REJECT.")
        resp = self._complete([{"role": "user", "content": prompt}],
                              model=self.cfg.provider.model,
                              max_tokens=self.cfg.provider.decision_max_tokens,
                              call_site="acceptance", ctx=ctx)
        said = (resp.text or "").strip().upper()
        if said.startswith("ACCEPT"):
            return True, "prompt_accept"
        if said.startswith("REJECT"):
            return False, "prompt_reject"
        self._event(event="acceptance_unparseable", raw=said)
        return False, "prompt_unparseable_treated_as_reject"

    # -- Optimizer interface (the driver below is the real control flow) ----

    def propose(self, state: State, ctx: RunContext) -> List[Candidate]:
        raise NotImplementedError("AgentRefinement drives its own loop; see run()")

    def accept(self, state, cand, scores):
        raise NotImplementedError("AgentRefinement drives its own loop; see run()")

    def stop(self, state, ctx):
        raise NotImplementedError("termination is delegated to harness/termination.py")

    # -- driver -------------------------------------------------------------

    def run(self, seq_id: str, start_seq: str, ctx: RunContext) -> AgentResult:
        """Refine one sequence.

        ``BudgetExhausted`` is NOT caught: a budget overrun aborts.
        """
        from ..termination import TerminationController

        if isinstance(self.provider, RecordingProvider):
            self.provider.bind(seq_id)
        ctl = TerminationController(self._hcfg, condition="conservative")
        ctl.max_rounds = self.policy.round_budget
        # `rejected` is ordered (oldest first) and holds only candidates the acceptance axis
        # refused, so the proposer_memory axis can name exactly those.  It is maintained
        # unconditionally; with proposer_memory == "none" nothing reads it, which keeps the
        # "none" path free of any behavioural difference.
        tr, tried, rejected = ctx.trace, set(), []
        ctx.budget.start()
        try:
            seq = start_seq.strip().upper()
            sc = self._evaluate(seq, ctx)
            tr.write(seq_id=seq_id, round=0, step=0, event="evaluate", candidate_seq=seq,
                     properties_evaluated=PROPERTIES, scores=sc)
            start_sc = dict(sc)
            d = ctl.observe_start(seq, _to_rule_keys(sc))
            if d is not None:
                tr.write(seq_id=seq_id, round=0, step=0, event="stop", candidate_seq=seq,
                         properties_evaluated=PROPERTIES, scores=sc, stop_reason=d.reason)
                self._event(event="stop", seq_id=seq_id, stop_reason=d.reason, detail=d.detail)
                return AgentResult(seq_id, start_seq, seq, start_sc, sc, d.reason, 0,
                                   ctl.n_candidates, list(self._events))

            best_seq, best_sc = seq, dict(sc)
            step = 0
            stop_reason = "no_candidates"
            while True:
                rnd = ctl.mutate_rounds + 1
                target = self._choose_target(best_sc, best_seq, ctx)
                got = self._propose_once(best_seq, best_sc, target, tried, ctx,
                                         rejected=rejected)
                if got is None:
                    got, stop_reason = self._apply_fallback(best_seq, best_sc, target, tried, ctx,
                                                            rejected=rejected)
                    if got is None:
                        tr.write(seq_id=seq_id, round=rnd, step=step, event="stop",
                                 candidate_seq=best_seq, properties_evaluated=PROPERTIES,
                                 scores=best_sc, stop_reason=stop_reason)
                        self._event(event="stop", seq_id=seq_id, stop_reason=stop_reason)
                        break
                child, meta = got
                tried.add(child)
                step += 1
                measured = meta["measured"]
                trace_edit = as_trace_edit(measured)
                if trace_edit is None:
                    self._event(event="edit_not_single_residue", parent=best_seq, child=child,
                                measured=measured)
                tr.write(seq_id=seq_id, round=rnd, step=step, event="propose",
                         parent_seq=best_seq, candidate_seq=child, edit=trace_edit)
                cand_sc = self._evaluate(child, ctx)
                tr.write(seq_id=seq_id, round=rnd, step=step, event="evaluate",
                         parent_seq=best_seq, candidate_seq=child, edit=trace_edit,
                         properties_evaluated=PROPERTIES, scores=cand_sc)
                ok, why = self._accept(best_sc, cand_sc, target, child, measured, ctx)
                tr.write(seq_id=seq_id, round=rnd, step=step,
                         event="accept" if ok else "reject", parent_seq=best_seq,
                         candidate_seq=child, edit=trace_edit,
                         properties_evaluated=PROPERTIES, scores=cand_sc, accept_reason=why)
                if ok:
                    best_seq, best_sc = child, dict(cand_sc)
                elif child not in rejected:
                    rejected.append(child)
                d = ctl.observe(child, "mutate", _to_rule_keys(cand_sc))
                if d is not None:
                    stop_reason = d.reason
                    tr.write(seq_id=seq_id, round=rnd, step=step, event="stop",
                             candidate_seq=best_seq, properties_evaluated=PROPERTIES,
                             scores=best_sc, stop_reason=stop_reason)
                    self._event(event="stop", seq_id=seq_id, stop_reason=stop_reason,
                                detail=d.detail)
                    break
            return AgentResult(seq_id, start_seq, best_seq, start_sc, best_sc, stop_reason,
                               ctl.mutate_rounds, ctl.n_candidates, list(self._events))
        finally:
            ctx.budget.stop()

    # -- axis: fallback -----------------------------------------------------

    def _apply_fallback(self, seq: str, sc: Dict[str, float], target: str, tried: set,
                        ctx: RunContext, rejected: Optional[Sequence[str]] = None):
        fb = self.policy.fallback
        self._event(event="fallback", policy=fb, parent=seq, target=target)
        if fb == "stop":
            return None, "proposer_exhausted"
        if fb == "next_candidate":
            for t in TARGETS:
                if t == target:
                    continue
                got = self._propose_once(seq, sc, t, tried, ctx, rejected=rejected)
                if got is not None:
                    return got, ""
            return None, "proposer_exhausted"
        got = self._propose_once(seq, sc, target, tried, ctx, proposer="rule")
        if got is None:
            return None, "proposer_exhausted"
        return got, ""

    # -- evaluation ---------------------------------------------------------

    def _evaluate(self, seq: str, ctx: RunContext) -> Dict[str, float]:
        """Score one sequence on the CONFIGURED hemolysis scale.

        The accessor has to be chosen here, because ``PredictorProxy.predict`` is the
        *calibrated* accessor: for the self-trained backend it applies the calibration map
        unconditionally, whatever ``hemolysis_scale`` says (``predict_raw`` is the raw one;
        for "released" the two agree, since no calibration is defined for it).  Calling
        ``predict`` unconditionally would make an ``AGENTP_HEMOLYSIS_SCALE=raw`` sensitivity
        run silently report calibrated values while its manifest claimed "raw" --- the exact
        class of mislabelled result CLAUDE.md constraint 4 exists to prevent.
        """
        key = seq.strip().upper()
        if self._hcfg.scoring.hemolysis_scale == "raw":
            pred = ctx.proxy.predict_raw([seq], PROPERTIES)[key]
        else:
            pred = ctx.proxy.predict([seq], PROPERTIES)[key]
        return scoring.score_record(pred)


def checkpoint_hashes(cfg: AgentConfig) -> Dict[str, str]:
    """Every checkpoint file's full SHA256 for the active backend (9 files: 3 models x
    {model.pt, config.yaml, network.py}).

    ``proxy.model_versions`` records only the three ``model.pt`` hashes, truncated to 16 hex
    characters, which is enough to tell two runs apart but not enough to identify the weights
    against ``experiments/config/checkpoints.toml``.  Weights are not in git, so that file is
    the only record of which weights a result used, and the manifest should carry all of it.
    ``verify`` also re-checks the files on disk, so a manifest cannot claim hashes that the
    run did not actually load.
    """
    from ..checkpoints import resolve_dir, verify
    backend = cfg.harness.scoring.predictor
    return dict(verify(backend, resolve_dir(backend)))


def predictor_calls_cumulative(proxy: PredictorProxy) -> Optional[int]:
    """Distinct forwards ever recorded in this cache for the backend's model versions.

    "Cumulative" is defined concretely as the number of ``(model_version, sequence)`` rows the
    cache holds for the three active model versions: that is every cache-miss forward ever paid
    for into this file, across runs, which is the quantity a campaign-level cost table needs
    next to this run's own ``predictor_calls``.  It is NOT a sum of per-run counters, and it
    does not count cache hits.  Returns None if the cache cannot be read rather than guessing.
    """
    try:
        versions = list(proxy.model_versions.values())
        q = ",".join("?" * len(versions))
        cur = proxy._db.execute(
            f"SELECT COUNT(*) FROM raw_predictions WHERE model_version IN ({q})", versions)
        return int(cur.fetchone()[0])
    except Exception:
        return None


def _to_rule_keys(sc: Dict[str, float]) -> Dict[str, float]:
    """Trace/scoring keys -> the sol/nf/hem keys termination.py and aggressive.py use."""
    return {"sol": sc["solubility"], "nf": sc["nonfouling"], "hem": sc["hemolysis"]}


# ---------------------------------------------------------------------------
# Run directory / entry point
# ---------------------------------------------------------------------------

#: Debug runs never land in the production run tree.  A debug number that leaks
#: into an analysis script is worse than no number at all.
RUN_ROOT = {"production": "runs", "debug": "runs_debug"}


#: ``repo_root`` means the REPOSITORY root everywhere in this module, and run directories are
#: always ``<repo>/experiments/<runs|runs_debug>/``.  Getting this wrong is not cosmetic: only
#: ``experiments/runs/`` is covered by .gitignore, so a run that lands in ``<repo>/runs/`` would
#: be offered up for commit -- run outputs (and recorded raw API responses) do not belong in git.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def run_dir_for(cfg: AgentConfig, exp_id: str, repo_root: Optional[Path] = None) -> Path:
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    return root / "experiments" / RUN_ROOT[cfg.purpose] / exp_id


#: Files a run writes.  Reusing an exp_id must not blend two runs together.
RUN_OUTPUTS = ("trace.jsonl", "agent_events.jsonl", RECORD_FILENAME, "results.json",
               "manifest.json")


class RunDirNotEmpty(RuntimeError):
    """The run directory already holds output from an earlier run."""


def resolve_replay_source(where: Path | str) -> Path:
    """Accept either the recording file itself or the run directory that holds it."""
    p = Path(where)
    return p if p.is_file() or p.suffix == ".jsonl" else p / RECORD_FILENAME


def assert_run_dir_fresh(run_dir: Path, *, ignore: Sequence[str] = ()) -> None:
    """Refuse to write into a directory that already holds a run's output.

    ``TraceWriter`` and the response recorder both open their files in APPEND mode, so reusing
    an ``exp_id`` silently concatenates two runs: the trace grows past what the run actually
    did and the recording accumulates duplicate keys.  Replay then still appears to succeed,
    because the stored keys are ``(seq_id, call_site, index)`` and a later line simply
    overwrites an earlier one --- so the corruption is invisible exactly where it would do the
    most damage.  Observed for real while running the first debug round (a trace of 77 lines
    for a 40-line run, and 57 recorded responses for 30 calls, after two aborted attempts had
    written into the same directory).

    Deleting the operator's data automatically would be worse, so this raises and names the
    files instead.

    ``ignore`` exempts a name that is an INPUT to this run rather than its output.  The one
    real case is a replay reading the recording that lives in this same directory: the file
    is being read, not appended to, so treating it as stale output made same-directory replay
    impossible (AUDIT 37.8).  The replay tests missed that because they record under one
    exp_id and replay under another.
    """
    present = [n for n in RUN_OUTPUTS if n not in ignore and (run_dir / n).exists()]
    if present:
        raise RunDirNotEmpty(
            f"{run_dir} already contains output from an earlier run: {present}. "
            "The trace and the response recording are opened in append mode, so continuing "
            "would blend two runs into one set of files. Use a new exp_id, or delete these "
            "files first."
        )


def build_provider(cfg: AgentConfig, run_dir: Path, *, mode: str,
                   inner: Optional[Provider] = None,
                   replay_from: Optional[Path] = None) -> Optional[Provider]:
    """Wrap the configured vendor in record or replay.

    ``mode="replay"`` needs no vendor client at all --- that is the point: a
    replay must not be able to make a live call.  It also needs ``replay_from``:
    a recording is an INPUT, and it belongs to the run that produced it, not to
    the run being written now (see ``resolve_replay_source``).
    """
    if mode == "replay":
        src = resolve_replay_source(replay_from if replay_from is not None else run_dir)
        return RecordingProvider(None, src, mode="replay")
    base = inner if inner is not None else PROVIDER_REGISTRY[cfg.provider.provider]()
    return RecordingProvider(base, run_dir / RECORD_FILENAME, mode="record")


def refine_sequences(cfg: AgentConfig, sequences: Sequence[Tuple[str, str]], *,
                     exp_id: str, mode: str = "record", cache_path: Optional[Path] = None,
                     provider: Optional[Provider] = None,
                     proxy: Optional[PredictorProxy] = None,
                     replay_from: Optional[Path] = None,
                     repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Refine ``[(seq_id, sequence), ...]`` and write trace + manifest.

    Returns a summary dict.  Writes ``trace.jsonl`` (schema-valid),
    ``agent_events.jsonl`` (side-channel), ``llm_responses.jsonl`` (recordings)
    and ``manifest.json``.
    """
    from ..manifest import write_manifest

    assert_harness_config_active(cfg)
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    run_dir = run_dir_for(cfg, exp_id, root)
    run_dir.mkdir(parents=True, exist_ok=True)
    # On replay the recording in this directory is an input, not leftover output.
    assert_run_dir_fresh(run_dir, ignore=(RECORD_FILENAME,) if mode == "replay" else ())
    determinism = install_determinism(cfg.seed)

    if proxy is not None:
        budget = proxy.budget
        budget.predictor_limit = cfg.predictor_limit
        owns_proxy = False
    else:
        budget = Budget(predictor_limit=cfg.predictor_limit)
        # A private cache file by default: sharing one sqlite with another session invites
        # cross-run interference that no manifest would record.
        cache = Path(cache_path) if cache_path else (root / "experiments" / "cache" /
                                                     f"predictions_agent_{cfg.purpose}.sqlite")
        # `predictor` is passed explicitly: PredictorProxy otherwise defaults to the
        # process-wide config, which is the mismatch assert_harness_config_active guards.
        proxy = PredictorProxy(budget, cache, predictor=cfg.harness.scoring.predictor)
        owns_proxy = True
    prov = provider if provider is not None else build_provider(
        cfg, run_dir, mode=mode, replay_from=replay_from)
    results: List[AgentResult] = []
    try:
        with TraceWriter(run_dir / "trace.jsonl", exp_id, budget) as tr:
            for seq_id, seq in sequences:
                opt = AgentRefinement(cfg, prov, events_path=run_dir / "agent_events.jsonl")
                ctx = RunContext(proxy=proxy, budget=budget, trace=tr, seed=cfg.seed)
                results.append(opt.run(seq_id, seq, ctx))
    finally:
        if isinstance(prov, RecordingProvider) and provider is None:
            prov.close()
        if owns_proxy:
            proxy.close()

    summary = {
        "exp_id": exp_id, "mode": mode, "purpose": cfg.purpose,
        "n_sequences": len(results),
        "stop_reasons": {r: sum(x.stop_reason == r for x in results)
                         for r in sorted({x.stop_reason for x in results})},
        "rows": [{"seq_id": x.seq_id, "start_seq": x.start_seq, "final_seq": x.final_seq,
                  "start_S": x.start_scores["S"], "final_S": x.final_scores["S"],
                  "delta_S": x.final_scores["S"] - x.start_scores["S"],
                  "length_delta": len(x.final_seq) - len(x.start_seq),
                  "stop_reason": x.stop_reason, "rounds": x.rounds,
                  "n_candidates": x.n_candidates} for x in results],
    }
    (run_dir / "results.json").write_text(json.dumps(summary, indent=2))

    served = sorted({e.get("model_served") for x in results for e in x.events
                     if e.get("event") == "llm_call" and e.get("model_served")})
    try:
        ckpt = checkpoint_hashes(cfg)
    except Exception as e:                       # identity check failed -> record the failure
        ckpt = {"error": repr(e)}
    cumulative = predictor_calls_cumulative(proxy)
    cfgd = cfg.manifest_dict()
    cfgd["determinism"] = determinism
    cfgd["mode"] = mode
    # Parity with the llm_logging manifest: the seed is forwarded to the provider on every
    # completion (`seed=self.cfg.seed`, _chat above), so the value that reaches the API is
    # recorded under the same key both paths use.  Top-level `seed` records the run's seed;
    # this records what was put in the requests.  On a run that makes no call (proposer/
    # target_selection/acceptance all non-LLM) it states what WOULD be sent -- the LLM call
    # count in the same manifest says whether any request carried it.
    cfgd["seed_forwarded_to_api"] = cfg.seed
    write_manifest(
        run_dir, exp_id=exp_id, config=cfgd, seed=cfg.seed, budget=budget,
        model_versions={"controller_llm_requested": cfg.provider.model,
                        "inner_llm_requested": cfg.provider.inner_model,
                        "controller_llm_served": ",".join(served) or None,
                        **proxy.model_versions},
        repo=str(root),
        extra={"summary": summary, "determinism": determinism,
               "record_file": RECORD_FILENAME,
               # All 9 checkpoint files' full SHA256 for the active backend; model_versions
               # carries only the three model.pt hashes, truncated.  Weights are not in git.
               "checkpoint_sha256": ckpt,
               # This run, and every cache-miss forward ever paid into this cache file for the
               # active model versions (definition in predictor_calls_cumulative).
               "predictor_calls_this_run": budget.predictor_calls,
               "predictor_calls_cumulative": cumulative,
               "cache_hits_this_run": budget.cache_hits,
               "cache_hit_rate_this_run": budget.cache_hit_rate,
               # Promoted to the top of `extra` because config.require_scale_in_manifest and
               # every cost/stop-reason table look here: a run with no recorded scale does not
               # count (AUDIT 15, 30.8-1), and burying it inside `summary` invites exactly the
               # silent omission that section flagged.
               "hemolysis_scale": cfg.harness.scoring.hemolysis_scale,
               "stop_reasons": summary["stop_reasons"],
               "predictor": cfg.harness.scoring.predictor,
               "reimplementation_notice": (
                   "Re-implementation, not a replica of the submitted loop: the submitted runs "
                   "have no logs, the controller model version is unrecoverable (an alias was "
                   "recorded), and the inner mutation call changed vendor. Record/replay "
                   "consistency is the only correctness criterion. See the module docstring and "
                   "AUDIT.md.")},
    )
    return summary
