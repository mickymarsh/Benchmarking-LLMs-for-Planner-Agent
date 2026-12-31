"""Evaluators for the Planner Agent (Auto Mode) rubric.

Sections: (1) canonical GT parser, (2) plan flattening + global order, (3) deterministic metrics
(hallucination, tool/param F1, order), (4) LLM-as-a-Judge, (5) Langfuse item-level + run-level evaluators.
"""
from __future__ import annotations

import ast
import asyncio
import heapq
import json
import re
from dataclasses import dataclass, field
from typing import Any

import litellm
from langfuse import Evaluation

from config import judge_model as _default_judge_model
from registry import DIM_STAGE, STAGE_DIM, ToolSpec, get_registry, value_issue
from schemas import JudgeVerdict, PlannerResponse

DIM_PREFIX = {"prep": "prep", "rep": "rep", "qc": "qc"}
DIM_KEYS = {"prep": "preprocessing", "rep": "representation_learning", "qc": "qc"}


# =====================================================================================
# 1. Canonical GT parser
# =====================================================================================
def _split_top(text: str, delim_re: str) -> list[str]:
    """Split on delim at bracket depth 0 and outside quotes."""
    pat, parts, buf, depth, quote, i = re.compile(delim_re), [], [], 0, None, 0
    while i < len(text):
        ch = text[i]
        if quote:
            buf.append(ch)
            quote = None if ch == quote else quote
            i += 1
            continue
        if ch in "\"'" and not (ch == "'" and i > 0 and text[i - 1].isalnum()):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if depth == 0 and not quote:
            m = pat.match(text, i)
            if m and m.end() > i:
                parts.append("".join(buf))
                buf, i = [], m.end()
                continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _paren_inner(rest: str) -> str:
    depth = 0
    for i, ch in enumerate(rest):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0:
            return rest[1:i]
    return rest[1:]


def _literal(v: str) -> Any:
    try:
        return ast.literal_eval(v.strip())
    except Exception:
        return None  # symbolic value (e.g. batch_col) -> treated as key-only


def parse_gt_entry(raw: str) -> list[tuple[str, dict[str, Any]]]:
    """'QCConfig (num_batches=12, ref_mz)' -> [('QCConfig', {'num_batches': 12, 'ref_mz': None})].

    Handles: case, trailing '.', '()' suffix, prose parentheticals, 'A or B' alternatives and
    'Individual LatentSpaceQC methods (a, b, ...)'. Unknown names are returned lower-cased as-is.
    """
    reg, s = get_registry(), raw.strip()
    m = re.match(r"^Individual\s+(\w+)\s+methods\s*\((.*)\)\s*$", s, re.I | re.S)
    if m:
        out = []
        for n in _split_top(m.group(2), r","):
            n = n.strip()
            out.append((reg.resolve(f"{m.group(1)}.{n}") or reg.resolve(n) or n.lower(), {}))
        return out
    results = []
    for alt in _split_top(s, r"\s+or\s+"):
        nm = re.match(r"\s*([A-Za-z_][\w\.]*)", alt)
        if not nm:
            continue
        name = nm.group(1).rstrip(".")
        canon = reg.resolve(name) or name.lower()
        spec = reg.specs.get(canon)
        rest, params = alt[nm.end():].strip(), {}
        if rest.startswith("(") and spec is not None:
            for piece in _split_top(_paren_inner(rest), r","):
                kv = re.match(r"^\s*(\w+)\s*=\s*(.+)$", piece, re.S)
                if kv and kv.group(1) in spec.props:
                    params[kv.group(1)] = _literal(kv.group(2))
                else:
                    first = re.match(r"^\s*(\w+)", piece)
                    if first and first.group(1) in spec.props:  # 'n_alignment_bins set for ...' -> key only
                        params.setdefault(first.group(1), None)
        results.append((canon, params))
    return results


@dataclass
class GTDim:
    critical: dict[str, dict[str, Any]] = field(default_factory=dict)  # tool -> required params
    moderate: set[str] = field(default_factory=set)
    reasoning: str = ""


@dataclass
class GTCase:
    case_id: str
    dims: dict[str, GTDim]
    w4: int
    qc_pre: list[str]   # ordered critical pre-embedding QC tools
    qc_post: list[str]  # ordered critical post-embedding QC tools
    unknown_names: list[str] = field(default_factory=list)


def parse_gt_case(expected: dict[str, Any], case_id: str = "?") -> GTCase:
    reg = get_registry()
    unknown: list[str] = []

    def collect(entries: list[str], into: GTDim | None, moderate: bool) -> list[str]:
        names = []
        for e in entries:
            for name, params in parse_gt_entry(e):
                if name not in reg.specs:
                    unknown.append(name)
                names.append(name)
                if into is None:
                    continue
                if moderate:
                    into.moderate.add(name)
                else:
                    into.critical.setdefault(name, {}).update(params)
        return names

    dims = {"prep": GTDim(), "rep": GTDim(), "qc": GTDim()}
    for d in ("prep", "rep"):
        blk = expected[DIM_KEYS[d]]
        dims[d].reasoning = blk.get("gt_reasoning", "")
        collect(blk.get("critical", []), dims[d], False)
        collect(blk.get("moderate", []), dims[d], True)
    qc = expected["qc"]
    dims["qc"].reasoning = qc.get("gt_reasoning", "")
    pre = collect(qc["pre_embedding"].get("critical", []), dims["qc"], False)
    post = collect(qc["post_embedding"].get("critical", []), dims["qc"], False)
    collect(qc["pre_embedding"].get("moderate", []), dims["qc"], True)
    collect(qc["post_embedding"].get("moderate", []), dims["qc"], True)
    # optional extension: outputs.<dim>.required_params = {tool: {key: value}}
    for d in dims:
        for tool, params in (expected[DIM_KEYS[d]].get("required_params") or {}).items():
            canon = reg.resolve(tool) or tool.lower()
            dims[d].critical.setdefault(canon, {}).update(params)
    for d in dims:  # critical wins over moderate
        dims[d].moderate -= set(dims[d].critical)
    return GTCase(case_id, dims, int(qc.get("w4", 0)), pre, post, sorted(set(unknown)))


# =====================================================================================
# 2. Plan flattening and global execution order
# =====================================================================================
@dataclass
class PredCall:
    pos: int
    step_id: str
    step_stage: str
    raw: str
    canon: str | None
    spec: ToolSpec | None
    dim: str
    args: dict[str, Any]
    inputs: dict[str, Any]


def linearize(plan: PlannerResponse) -> list[PredCall]:
    """Kahn topological sort of steps via depends_on (ties -> listed order), then tools in listed order.
    Cycles / unknown dependencies fall back to listed order."""
    reg, steps = get_registry(), plan.steps
    idx = {s.step_id: i for i, s in enumerate(steps)}
    indeg = [0] * len(steps)
    children: dict[int, list[int]] = {i: [] for i in range(len(steps))}
    for i, s in enumerate(steps):
        for dep in set(s.depends_on):
            if dep in idx and idx[dep] != i:
                children[idx[dep]].append(i)
                indeg[i] += 1
    heap = [i for i, d in enumerate(indeg) if d == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        i = heapq.heappop(heap)
        order.append(i)
        for c in children[i]:
            indeg[c] -= 1
            if indeg[c] == 0:
                heapq.heappush(heap, c)
    order += [i for i in range(len(steps)) if i not in order]  # cycle remainder
    calls: list[PredCall] = []
    for i in order:
        s = steps[i]
        for t in s.tools_used:
            canon = reg.resolve(t.tool)
            spec = reg.specs.get(canon) if canon else None
            dim = spec.dim if spec else STAGE_DIM[s.stage]
            calls.append(PredCall(len(calls), s.step_id, s.stage, t.tool, canon, spec, dim, t.args, t.inputs))
    return calls


# =====================================================================================
# 3. Deterministic metrics
# =====================================================================================
def hallucination_score(calls: list[PredCall], dim: str) -> tuple[int, list[str]]:
    """0 none | -1 altered/unrecognised parameter key or invalid enum/type | -2 invented tool name."""
    invented = [c.raw for c in calls if c.dim == dim and c.spec is None]
    if invented:
        return -2, [f"invented tool: {n}" for n in invented]
    issues = []
    for c in calls:
        if c.dim != dim or c.spec is None:
            continue
        for k in sorted(set(c.args) | set(c.inputs)):
            if k not in c.spec.props:
                issues.append(f"{c.canon}: unknown parameter key '{k}'")
        for k, v in c.args.items():
            msg = value_issue(c.spec, k, v)
            if msg:
                issues.append(f"{c.canon}: {msg}")
    return (-1, issues) if issues else (0, [])


def _norm_val(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return tuple(sorted(str(x).lower() for x in v))
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return str(v).strip().lower()


def tool_selection(calls: list[PredCall], gt: GTDim, dim: str) -> dict[str, Any]:
    """F1 on tool sets with moderate tools neutral (never FP, never FN), plus required-param validation."""
    reg = get_registry()
    pred = {c.canon for c in calls if c.dim == dim and c.canon and not c.spec.neutral}
    crit, mod = set(gt.critical), gt.moderate
    tp, fn = pred & crit, crit - pred
    fp = pred - crit - mod
    prec = len(tp) / (len(tp) + len(fp)) if (tp or fp) else (1.0 if not crit else 0.0)
    rec = len(tp) / len(crit) if crit else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    merged: dict[str, dict[str, Any]] = {}
    merged_keys: dict[str, set[str]] = {}
    for c in calls:
        if c.canon:
            merged.setdefault(c.canon, {}).update(c.args)
            merged_keys.setdefault(c.canon, set()).update(c.args, c.inputs)
    mismatches = []
    for tool, req in gt.critical.items():
        if tool not in tp:
            continue
        for k, want in req.items():
            if k not in merged_keys[tool]:
                mismatches.append(f"{tool}.{k} missing")
            elif want is not None and (k not in merged[tool] or _norm_val(merged[tool][k]) != _norm_val(want)):
                mismatches.append(f"{tool}.{k}: expected {want!r}, got {merged[tool].get(k, '<via inputs>')!r}")
    if f1 >= 1.0 - 1e-9:
        score = 2 if not mismatches else 1
    else:
        score = 1 if f1 >= 0.5 else 0
    return {"score": score, "f1": f1, "precision": prec, "recall": rec, "tp": sorted(tp), "fn": sorted(fn),
            "fp": sorted(fp), "neutral_included": sorted(pred & mod), "param_mismatches": mismatches}


EMBED = "<embedding>"  # anchor = earliest predicted representation-dimension call


def order_constraints(gt: GTCase, dim: str, mode: str = "dataflow") -> list[tuple[str, str]]:
    """order_critical pairwise precedence constraints (a must run before b) derived from the GT.

    The GT file has no explicit order_critical field, so it is derived (see README):
      dataflow (default): minimal data-flow rules among GT-critical tools.
      listed: every pair in the order the GT lists its critical tools.
    Dim 1 (always) = preprocessing chain. Dim 3 (only if w4 == 1) = pre-embedding QC before
    remove_reporter_ions, post-embedding QC after it and after the embedding.
    """
    pairs: list[tuple[str, str]] = []
    if dim == "prep":
        crit = list(gt.dims["prep"].critical)
        if mode == "listed":
            return [(a, b) for i, a in enumerate(crit) for b in crit[i + 1:]]
        has = set(crit)
        chain = [t for t in ("find_files", "open_maybe_gzip", "load_spectra") if t in has]
        pairs += [(a, b) for i, a in enumerate(chain) for b in chain[i + 1:]]
        spectrum_lvl = [t for t in ("filter_valid_precursor", "filter_min_peaks") if t in has]
        peak_lvl = [t for t in ("remove_reporter_ions", "filter_mz_range", "remove_noise_peaks") if t in has]
        if "load_spectra" in has:
            pairs += [("load_spectra", t) for t in spectrum_lvl + peak_lvl + (["normalize_retention_time"] if "normalize_retention_time" in has else [])]
        pairs += [(a, b) for a in spectrum_lvl for b in peak_lvl]
        if {"get_reporter_channels", "remove_reporter_ions"} <= has:
            pairs.append(("get_reporter_channels", "remove_reporter_ions"))
        return pairs
    if dim == "qc" and gt.w4 == 1:
        pre, post, rri = gt.qc_pre, gt.qc_post, "remove_reporter_ions"
        if mode == "listed":
            pairs += [(a, b) for i, a in enumerate(pre) for b in pre[i + 1:]]
            pairs += [(a, b) for i, a in enumerate(post) for b in post[i + 1:]]
        else:
            plots = [t for t in pre if t not in ("QCConfig", "QCResult")]
            if "QCConfig" in pre and "QCResult" in pre:
                pairs.append(("QCConfig", "QCResult"))
            pairs += [("QCResult", p) for p in plots if "QCResult" in pre]
            if "LatentQCConfig" in post:
                pairs += [("LatentQCConfig", t) for t in post if t != "LatentQCConfig"]
            if "LatentSpaceQC.run_all" in post and "LatentQCResult.summary" in post:
                pairs.append(("LatentSpaceQC.run_all", "LatentQCResult.summary"))
        pairs += [(t, rri) for t in pre]                     # pre-embedding QC before reporter removal
        pairs += [(rri, t) for t in post] + [(EMBED, t) for t in post]
        return list(dict.fromkeys(pairs))
    return pairs


def order_score(calls: list[PredCall], pairs: list[tuple[str, str]]) -> dict[str, Any]:
    pos: dict[str, int] = {}
    for c in calls:
        if c.canon:
            pos.setdefault(c.canon, c.pos)
    rep_pos = [c.pos for c in calls if c.dim == "rep" and c.canon]
    if rep_pos:
        pos[EMBED] = min(rep_pos)
    ok, bad = 0, []
    for a, b in pairs:
        if a in pos and b in pos and pos[a] < pos[b]:
            ok += 1
        else:
            bad.append(f"{a} < {b}" + ("" if (a in pos and b in pos) else " (tool missing)"))
    frac = ok / len(pairs) if pairs else 1.0
    return {"score": 2 if frac >= 1.0 - 1e-9 else (1 if frac >= 0.5 else 0), "fraction": frac,
            "n_constraints": len(pairs), "violated": bad}


# =====================================================================================
# 4. LLM-as-a-Judge (Reasoning Quality)
# =====================================================================================
_JUDGE_FOCUS = {
    "prep": "Is the preprocessing reasoning scientifically valid and faithful to the query context?",
    "rep": "Is the embedding model choice justified for the stated biological objective?",
    "qc": "Is the QC tool selection (what to check, and before/after which step) justified by the query?",
}
JUDGE_SYSTEM = """You are a strict but fair reviewer of proteomics (MS2/TMT) analysis plans.
You compare a PREDICTED reasoning against a GROUND-TRUTH reasoning for ONE pipeline stage.
Judge scientific validity, faithfulness to the query, and logical alignment with the ground truth.
Do NOT penalise different phrasing, extra harmless detail, or a different but scientifically valid way to say the same thing.
Scale: 2 = sound, complete logic aligned with ground truth; 1 = partially correct or a minor scientific omission;
0 = flawed, contradictory, or unsupported logic (also use 0 if no reasoning is given).
Respond with ONLY a JSON object: {"justification": "<brief reasoning first>", "score": 0|1|2}."""


def stage_reasoning_text(plan: PlannerResponse, dim: str) -> str:
    stage = DIM_STAGE[dim]
    rats = [f"[{s.step_id}] {s.step_rationale}" for s in plan.steps if s.stage == stage]
    return f"Plan rationale: {plan.plan_rationale}\nStage step rationales:\n" + ("\n".join(rats) or "(none)")


async def judge_reasoning(query: str, gt_reasoning: str, predicted: str, stage_tools: list[str],
                          dim: str, model: str | None = None) -> JudgeVerdict:
    model = model or _default_judge_model()
    user = (f"STAGE: {DIM_STAGE[dim]}\nFOCUS: {_JUDGE_FOCUS[dim]}\n\nUSER QUERY:\n{query}\n\n"
            f"GROUND-TRUTH REASONING:\n{gt_reasoning}\n\nPREDICTED PLAN (tools in this stage): "
            f"{', '.join(stage_tools) or '(none)'}\n\nPREDICTED REASONING:\n{predicted}")
    last: Exception | None = None
    for _ in range(3):
        try:
            r = await litellm.acompletion(
                model=model, temperature=0, response_format={"type": "json_object"}, num_retries=2, timeout=180,
                messages=[{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}])
            txt = r.choices[0].message.content or ""
            return JudgeVerdict.model_validate_json(txt[txt.find("{"): txt.rfind("}") + 1])
        except Exception as e:  # parse or API failure -> retry
            last = e
    raise RuntimeError(f"judge failed: {last}")


# =====================================================================================
# 5. Langfuse evaluators
# =====================================================================================
def raw_to_norm(w4: int, tool: int, reason: int, hall: int, order: int) -> tuple[float, float, float]:
    raw = tool + reason + hall + w4 * order
    smax = 2 * (1 + 1 + w4)
    return raw, smax, raw / smax


def make_item_evaluator(judge_model: str | None = None, order_mode: str = "dataflow"):
    async def planner_evaluator(*, input, output, expected_output, metadata=None, **kwargs) -> list[Evaluation]:
        query = (input or {}).get("query", "") if isinstance(input, dict) else str(input)
        gt = parse_gt_case(expected_output, (metadata or {}).get("case_id", "?"))
        plan_dict = (output or {}).get("plan")
        plan = PlannerResponse.model_validate(plan_dict) if plan_dict else None
        calls = linearize(plan) if plan else []
        evals: list[Evaluation] = []
        norms: list[float] = []
        judge_errors = 0

        async def judge(dim: str) -> tuple[int, str]:
            nonlocal judge_errors
            if plan is None:
                return 0, "no parseable plan"
            tools = sorted({c.canon or c.raw for c in calls if c.dim == dim})
            try:
                v = await judge_reasoning(query, gt.dims[dim].reasoning, stage_reasoning_text(plan, dim), tools, dim, judge_model)
                return int(v.score), v.justification
            except Exception as e:
                judge_errors += 1
                return 0, f"JUDGE_ERROR: {e}"

        verdicts = dict(zip(("prep", "rep", "qc"), await asyncio.gather(*(judge(d) for d in ("prep", "rep", "qc")))))
        for d in ("prep", "rep", "qc"):
            p = DIM_PREFIX[d]
            w4 = 1 if d == "prep" else (0 if d == "rep" else gt.w4)
            hall, hall_msgs = hallucination_score(calls, d)
            ts = tool_selection(calls, gt.dims[d], d)
            rs, why = verdicts[d]
            od = {"score": 0, "fraction": 0.0, "n_constraints": 0, "violated": []}
            if w4:
                od = order_score(calls, order_constraints(gt, d, order_mode)) if calls else {**od, "violated": ["no plan"]}
            raw, smax, norm = raw_to_norm(w4, ts["score"], rs, hall, od["score"])
            norms.append(norm)
            tool_cmt = (f"F1={ts['f1']:.2f} TP={ts['tp']} FN(missing critical)={ts['fn']} FP={ts['fp']} "
                        f"params={ts['param_mismatches']}")
            evals += [
                Evaluation(name=f"{p}_hallucination", value=float(hall), comment="; ".join(hall_msgs) or "clean"),
                Evaluation(name=f"{p}_tool_selection", value=float(ts["score"]), comment=tool_cmt, metadata=ts),
                Evaluation(name=f"{p}_reasoning", value=float(rs), comment=why),
            ]
            if w4:
                evals.append(Evaluation(name=f"{p}_order", value=float(od["score"]),
                                        comment=f"{od['fraction']:.2f} of {od['n_constraints']} satisfied; violated={od['violated']}",
                                        metadata=od))
            evals += [Evaluation(name=f"{p}_raw_score", value=float(raw), comment=f"max={smax}"),
                      Evaluation(name=f"{p}_norm_score", value=float(norm))]
        parse_failed = plan is None
        evals += [
            Evaluation(name="item_mean_norm_score", value=sum(norms) / 3,
                       comment=(output or {}).get("error") or ""),
            Evaluation(name="plan_parse_failed", value=float(parse_failed)),
            Evaluation(name="judge_errors", value=float(judge_errors)),
        ]
        return evals

    planner_evaluator.__name__ = "planner_evaluator"
    return planner_evaluator


def s_planner_run_evaluator(*, item_results, **kwargs) -> list[Evaluation]:
    """Run-level: S_Planner = 1/(3N) * sum_i sum_d S_{i,d}; also the clamped variant max(0, S_{i,d})."""
    rows = []
    for r in item_results:
        by = {e.name: e.value for e in r.evaluations}
        if all(f"{p}_norm_score" in by for p in DIM_PREFIX.values()):
            rows.append(by)
    n = len(rows)
    if not n:
        return [Evaluation(name="S_planner", value=0.0, comment="no scored items")]
    out = []
    mean = lambda xs: sum(xs) / len(xs)
    dim_means = {p: mean([r[f"{p}_norm_score"] for r in rows]) for p in DIM_PREFIX.values()}
    clamped = {p: mean([max(0.0, r[f"{p}_norm_score"]) for r in rows]) for p in DIM_PREFIX.values()}
    out.append(Evaluation(name="S_planner", value=sum(dim_means.values()) / 3, comment=f"N={n}"))
    out.append(Evaluation(name="S_planner_clamped", value=sum(clamped.values()) / 3, comment="per-item per-dim max(0, S)"))
    out += [Evaluation(name=f"{p}_norm_mean", value=v) for p, v in dim_means.items()]
    for p in DIM_PREFIX.values():
        for m in ("hallucination", "tool_selection", "reasoning", "order"):
            vals = [r[f"{p}_{m}"] for r in rows if f"{p}_{m}" in r]
            if vals:
                out.append(Evaluation(name=f"{p}_{m}_mean", value=mean(vals)))
    out += [Evaluation(name="n_items_scored", value=float(n)),
            Evaluation(name="plan_parse_failures", value=sum(r.get("plan_parse_failed", 0) for r in rows)),
            Evaluation(name="judge_errors_total", value=sum(r.get("judge_errors", 0) for r in rows))]
    return out
