"""LiteLLM-based Planner target function and system-prompt builder."""
from __future__ import annotations

import asyncio
import asyncio
import copy
import difflib
import fnmatch
import json
import os
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any
from xml.parsers.expat import model

import litellm
litellm.register_model(
    model_cost={
        "groq/openai/gpt-oss-120b": {
            "litellm_provider": "groq",
            "mode": "chat",
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
        },
        "gemini/gemini-4-hydrogen": {
            "litellm_provider": "gemini",
            "mode": "chat",
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
        },
        "gemini/gemini-3.8-flash": {
            "litellm_provider": "gemini",
            "mode": "chat",
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
        },
        "vercel_ai_gateway/google/gemma-4-31b-it": {
            "litellm_provider": "vercel_ai_gateway",
            "mode": "chat",
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
        },
        "vercel_ai_gateway/moonshotai/kimi-k3.1-pro": {
            "litellm_provider": "vercel_ai_gateway",
            "mode": "chat",
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
        },
        "vercel_ai_gateway/zai/glm-5.3-flash": {
            "litellm_provider": "vercel_ai_gateway",
            "mode": "chat",
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
        },
        "vercel_ai_gateway/google/gemini-4-hydrogen": {
            "litellm_provider": "vercel_ai_gateway",
            "mode": "chat",
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
        },
    }
)

from pydantic import ValidationError

from config import RESULTS_DIR, STRATEGIES, rs_claw_paths, slug
from registry import canonical_tool_name, get_registry
from schemas import PlannerResponse

litellm.drop_params = True  # silently drop params a given model/provider does not support (e.g. temperature)
litellm._turn_on_debug()
_TYPE_ABBR = {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "array": "list", "object": "dict"}


def _fmt_param(name: str, p: dict, required: bool) -> str:
    if "annotation" in p:
        t = p["annotation"]
    else:
        raw = p.get("type", "any")
        t = "|".join(_TYPE_ABBR.get(x, x) for x in ([raw] if isinstance(raw, str) else raw))
    enum = f" {{{','.join(map(str, p['enum']))}}}" if "enum" in p else ""
    return f"{name}{'*' if required else ''}:{t}{enum}"


def render_tools() -> str:
    reg, lines = get_registry(), []
    for s in reg.specs.values():
        if s.kind == "tool" and s.dim != "rep":
            params = ", ".join(_fmt_param(k, v, k in s.required) for k, v in s.props.items())
            out = f" -> {s.output[:90]}" if s.output else ""
            lines.append(f"- {s.name} [{s.category}] ({params}){out} :: {s.description}")
    return "\n".join(lines)


def render_data_structures() -> str:
    reg = get_registry()
    return "\n".join(
        f"- {n} ({s.description or 'data type'}) fields: " + ", ".join(f"{k}:{v['annotation']}" for k, v in s.props.items())
        for n, s in reg.specs.items() if s.kind == "datastruct")


def render_models() -> str:
    """Embedding models are ordinary registry tools (stage model_selection); shown in their own section."""
    return "\n".join(f"- {s.name}: {s.description} (call with inputs={{\"input_data\": <preprocessed spectra>}}, args={{}})"
                     for s in get_registry().specs.values() if s.kind == "tool" and s.dim == "rep")


def build_system_prompt() -> str:
    schema = json.dumps(PlannerResponse.model_json_schema(), separators=(",", ":"))
    return f"""You are the Planner Agent of a proteomics MS2 multi-agent system, running in AUTO mode.
Given a user query about mzML/mzid proteomics data, produce an execution plan in three stages:
  1. preprocessing            - load, filter, clean spectra
  2. representation_learning  - generate spectral embeddings with ONE of the representation models below
  3. qc                       - quality-control / diagnostics tools (before and/or after embedding, as the query requires)

HARD RULES
- Use ONLY tool names listed below (exact spelling). Never invent tools or parameter names.
- For every tool call, keys of "args" AND of "inputs" must be parameter names of that tool exactly as listed. "args" holds literal parameter values; "inputs" maps a parameter name to the source of its value: another call's output ("P2.spectra") or a data source ("data.base_path").
- Data structures listed below may appear in tools_used. Configuration types (QCConfig, LatentQCConfig): put the field values you set in "args". Result containers (QCResult): list them with args={{}} and inputs={{}} where they are produced, and reference their fields from downstream tools. Other data types are just inputs/outputs and must not be listed as tools.
- Execution order = topological order of "depends_on" between steps, then the order of "tools_used" inside a step. Make dependencies and ordering reflect what must run before what.
- Tool call ids: P1,P2,... preprocessing; R1,... representation; Q1,... qc. Step ids: step_1, step_2, ...
- Only include tools that the query needs; do not pad the plan. Ground numbers (batches, fractions, plex) in the query.
- Write plan_rationale and each step_rationale as concise scientific justification tied to the query.
- Do not output any labels such as critical/moderate. Output ONLY one JSON object (no markdown, no prose) matching this JSON Schema:
{schema}
Fixed values: "mode": "auto", "iteration": 1, "triggered_by": "user_query". "stage" is one of preprocessing | representation_learning | qc.

REPRESENTATION MODELS (list as a tool in a representation_learning step)
{render_models()}

DATA STRUCTURES
{render_data_structures()}

TOOLS  (name [category] (param*:type {{enum}}, ...) -> output :: description; * = required)
{render_tools()}
"""


def extract_json(text: str) -> str:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    i, j = t.find("{"), t.rfind("}")
    return t[i: j + 1] if i != -1 and j > i else t


async def run_planner(model: str, query: str, max_repairs: int = 1) -> dict[str, Any]:
    """Never raises: failures are returned as {"plan": None, "error": ...} so item count N stays stable."""
    messages = [{"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": f"User query:\n{query}"}]
    out: dict[str, Any] = {"model": model, "plan": None, "raw_response": None, "error": None,
                           "attempts": 0, "latency_s": 0.0, "total_tokens": 0, "cost_usd": None}
    t0 = time.time()
    for attempt in range(1 + max_repairs):
        out["attempts"] = attempt + 1
        try:
            # r = await litellm.acompletion(model=model, messages=messages, temperature=0,
            #                               response_format={"type": "json_object"}, max_tokens=8000,
            #                               num_retries=3, timeout=300)
            kwargs = {
                "model": model,
                "messages": messages,
                "response_format": {"type": "json_object"},
                "num_retries": 3,
                "timeout": 300,
            }
            if "gemini-4" in model or "gemini-3" in model:
                kwargs["temperature"] = 1.0
                kwargs["reasoning_effort"] = "low"   # or "medium" if you want deeper planning
                kwargs["max_tokens"] = 16384         # plenty of headroom for thoughts + JSON
            else:
                kwargs["temperature"] = 0
                kwargs["max_tokens"] = 8000

            r = await litellm.acompletion(**kwargs)
        except Exception as e:
            out["error"] = f"api_error: {type(e).__name__}: {e}"
            break
        text = r.choices[0].message.content or ""
        out["raw_response"] = text
        try:
            out["total_tokens"] += int(getattr(r.usage, "total_tokens", 0) or 0)
            out["cost_usd"] = (out["cost_usd"] or 0.0) + float(litellm.completion_cost(completion_response=r))
        except Exception:
            pass
        try:
            out["plan"] = PlannerResponse.model_validate_json(extract_json(text)).model_dump()
            out["error"] = None
            break
        except (ValidationError, ValueError) as e:
            out["error"] = f"invalid_plan: {str(e)[:600]}"
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"Your output was invalid: {str(e)[:800]}\nReturn ONLY the corrected JSON object."}]
    out["latency_s"] = round(time.time() - t0, 2)
    return out


# =====================================================================================
# RS-Claw progressive tool discovery:  skill -> doc -> call -> answer   (V_1 = empty)
# =====================================================================================
@lru_cache(maxsize=1)
def rs_claw_assets() -> dict[str, Any]:
    paths = rs_claw_paths()
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"RS-Claw files missing: {missing} (put the 5 JSON files in data/rs_claw/)")
    return {k: json.load(open(p)) for k, p in paths.items()}


def _clean_schema(s: Any) -> Any:
    """Make meta-tool schemas portable across providers: drop additionalProperties/default and
    collapse list-typed 'type' (e.g. ["string","object"]) to a single type."""
    if isinstance(s, dict):
        out = {}
        for k, v in s.items():
            if k in ("additionalProperties", "default"):
                continue
            if k == "type" and isinstance(v, list):
                v = "object" if "object" in v else v[0]
            out[k] = _clean_schema(v)
        return out
    if isinstance(s, list):
        return [_clean_schema(x) for x in s]
    return s


def meta_tool_specs() -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": _clean_schema(t["inputSchema"])}}
            for t in rs_claw_assets()["meta_tools"]["tools"]]


def render_meta_tools() -> str:
    lines = []
    for t in rs_claw_assets()["meta_tools"]["tools"]:
        props, req = t["inputSchema"].get("properties", {}), t["inputSchema"].get("required", [])
        sig = ", ".join(f"{k}{'*' if k in req else ''}" for k in props)
        lines.append(f"- {t['name']}({sig}): {t['description']}")
    return "\n".join(lines)


def build_rs_claw_system_prompt(tool_mode: str = "native") -> str:
    """Initial context only: skill summary layer + PlannerResponse schema (+ meta-tools in JSON-action mode)."""
    a = rs_claw_assets()
    schema = json.dumps(PlannerResponse.model_json_schema(), separators=(",", ":"))
    skills = json.dumps(a["skills_summary"], separators=(",", ":"))
    action_block = ""
    if tool_mode == "json":
        action_block = f"""
META-TOOLS (you have no native function calling here). On EVERY turn reply with exactly ONE JSON object and nothing else:
{{"action": "<skill|doc|call|filelist|answer>", "arguments": {{...}}}}
{render_meta_tools()}
Each reply is answered with an "Observation:" message."""
    return f"""You are the Planner Agent of a proteomics MS2 multi-agent system, running in AUTO mode.
Given a user query about mzML/mzid proteomics data, produce an execution plan in three stages:
  1. preprocessing            - load, filter, clean spectra
  2. representation_learning  - generate spectral embeddings with ONE model from the representation_models skill
  3. qc                       - quality-control / diagnostics tools (before and/or after embedding, as the query requires)

You start with NO tool documentation (V_1 = empty) and discover tools progressively through the meta-tools
skill -> doc -> call -> answer:
  skill(skill_name)  lists the brief catalog of one skill branch (does not unlock anything)
  doc(tool_id)       loads the full documentation of one tool ('kit.tool_name') incl. parameters, enums and the data
                     structures it uses, and unlocks it. Read the doc of EVERY tool you intend to put in the plan.
  call(...)          this is an offline planning benchmark: tools are never executed. Do not rely on call().
  filelist(...)      returns an illustrative file listing only.
  answer(response)   submit the FINAL plan as one JSON object (the PlannerResponse schema below). Call it once, last.
{action_block}
SKILL SUMMARY LAYER
{skills}

HARD RULES
- Plan only with tools whose documentation you have read. Never invent tools or parameter names.
- In the plan, "tool" is the tool's `name` from its doc (without the 'kit.' prefix), e.g. remove_reporter_ions.
- For every tool call, keys of "args" AND of "inputs" must be parameter names exactly as in that tool's doc; enum values must be valid. "args" holds literal values; "inputs" maps a parameter name to the source of its value: another call's output ("P2.spectra") or a data source ("data.base_path").
- Data structures shown in docs may appear in tools_used. Configuration types (e.g. QCConfig, LatentQCConfig): put the field values you set in "args". Result containers (e.g. QCResult): list them with args={{}} and inputs={{}} where they are produced, and reference their fields from downstream tools. Other data types are just inputs/outputs and must not be listed as tools.
- Execution order = topological order of "depends_on" between steps, then the order of "tools_used" inside a step. Make dependencies and ordering reflect what must run before what.
- Tool call ids: P1,P2,... preprocessing; R1,... representation; Q1,... qc. Step ids: step_1, step_2, ...
- Only include tools that the query needs; do not pad the plan. Ground numbers (batches, fractions, plex) in the query.
- Write plan_rationale and each step_rationale as concise scientific justification tied to the query.
- Do not output any labels such as critical/moderate. The plan passed to answer() must match this JSON Schema:
{schema}
Fixed values: "mode": "auto", "iteration": 1, "triggered_by": "user_query". "stage" is one of preprocessing | representation_learning | qc.
"""


@dataclass
class _State:
    query: str
    max_repairs: int
    unlocked: set[str] = field(default_factory=set)
    skills: list[str] = field(default_factory=list)
    traj: list[dict[str, Any]] = field(default_factory=list)
    plan: dict[str, Any] | None = None
    raw_answer: Any = None
    answer_attempts: int = 0
    error: str | None = None
    done: bool = False


_PATH_RE = re.compile(r"[\w./\\:~-]+\.(?:mzML|mzid)(?:\.gz)?", re.I)


def _mock_filelist(query: str, path: str, pattern: str | None) -> str:
    found = sorted(set(_PATH_RE.findall(query)))
    if not found:
        base = (path or ".").rstrip("/")
        found = [f"{base}/sample_{i:02d}.{ext}" for i in (1, 2) for ext in ("mzML.gz", "mzid.gz")]
    if pattern:
        found = [f for f in found if fnmatch.fnmatch(os.path.basename(f), pattern)]
    return json.dumps({"path": path or ".", "files": found, "mock": True,
                       "note": "Offline planning mode: illustrative listing. Refer to data in the plan via 'data.<name>' inputs."})


def _normalize_plan_names(obj: Any) -> Any:
    """kit.tool_name / CamelCase model names -> canonical registry names, so evaluators.py never sees prefixes."""
    obj = copy.deepcopy(obj)
    for step in (obj.get("steps") or []) if isinstance(obj, dict) else []:
        for tc in (step.get("tools_used") or []) if isinstance(step, dict) else []:
            if isinstance(tc, dict) and isinstance(tc.get("tool"), str):
                tc["tool"] = canonical_tool_name(tc["tool"])
    return obj


def _short(x: Any, n: int = 300) -> Any:
    s = json.dumps(x, default=str)
    return x if len(s) <= n else s[:n] + "..."


def _dispatch(st: _State, name: str, args: dict[str, Any], turn: int) -> str:
    """Execute one meta-tool call against the offline RS-Claw environment; returns the observation text."""
    a, ok = rs_claw_assets(), True
    docs, catalog, dstructs = a["tool_docs"], a["tool_catalog"], a["data_structures"]
    meta_names = [t["name"] for t in a["meta_tools"]["tools"]]
    if name == "skill":
        sk = args.get("skill_name")
        if sk not in catalog:
            ok, obs = False, f"Error: unknown skill_name {sk!r}. Valid: {list(catalog)}"
        else:
            if sk not in st.skills:
                st.skills.append(sk)
            obs = json.dumps({"skill": sk, "tools": catalog[sk],
                              "note": "Catalog only. Call doc(tool_id) to unlock a tool."}, separators=(",", ":"))
    elif name == "doc":
        tid = str(args.get("tool_id", ""))
        tid = next((k for k in docs if k.lower() == tid.lower()), tid)
        if tid not in docs:
            hints = difflib.get_close_matches(tid, list(docs), n=4, cutoff=0.5)
            by_name = [k for k, d in docs.items() if d["name"].lower() == tid.lower()]
            ok, obs = False, (f"Error: unknown tool_id {tid!r}; use the 'kit.tool_name' ids returned by skill(). "
                              f"Did you mean: {by_name or hints}")
        else:
            st.unlocked.add(tid)
            ds = {n: dstructs[n] for n in docs[tid].get("referenced_data_structures", []) if n in dstructs}
            obs = json.dumps({"doc": docs[tid], "data_structures": ds}, separators=(",", ":"))
    elif name == "call":
        tid = str(args.get("tool_id", ""))
        if tid not in st.unlocked:
            ok, obs = False, f"Error: tool {tid!r} is not unlocked. Call doc({tid!r}) first (skill -> doc -> call)."
        else:
            obs = ("Planning mode: this offline benchmark does not execute tools, so nothing was run. "
                   "Record this step in your plan and finish by calling answer(response) with the final plan.")
    elif name == "filelist":
        obs = _mock_filelist(st.query, str(args.get("path") or "."), args.get("pattern"))
    elif name == "answer":
        st.answer_attempts += 1
        resp = args.get("response")
        st.raw_answer = resp
        try:
            obj = json.loads(extract_json(resp)) if isinstance(resp, str) else resp
            if not isinstance(obj, dict):
                raise ValueError("response must be a JSON object matching the PlannerResponse schema")
            st.plan = PlannerResponse.model_validate(_normalize_plan_names(obj)).model_dump()
            st.done, obs = True, "Plan accepted."
        except (ValidationError, ValueError) as e:
            ok = False
            if st.answer_attempts > st.max_repairs:
                st.error, st.done = f"invalid_plan: {str(e)[:600]}", True
                obs = "Invalid plan; no repair attempts left."
            else:
                obs = f"Invalid plan: {str(e)[:800]}\nFix it and call answer(response) again."
    else:
        ok, obs = False, f"Error: unknown meta-tool {name!r}. Valid: {meta_names}"
    st.traj.append({"turn": turn, "action": name, "arguments": _short(args), "ok": ok, "obs_chars": len(obs)})
    return obs


def _parse_action(text: str) -> tuple[str, dict[str, Any]] | None:
    try:
        d = json.loads(extract_json(text))
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    name = d.get("action") or d.get("name") or d.get("tool")
    args = d.get("arguments", d.get("args", d.get("parameters", {})))
    return (name, args) if isinstance(name, str) and isinstance(args, dict) else None


def _account(out: dict[str, Any], r: Any) -> None:
    try:
        out["total_tokens"] += int(getattr(r.usage, "total_tokens", 0) or 0)
        out["cost_usd"] = (out["cost_usd"] or 0.0) + float(litellm.completion_cost(completion_response=r))
    except Exception:
        pass


class _ToolsUnsupported(Exception):
    pass


def _pick_tool_mode(model: str, requested: str | None) -> str:
    m = (requested or os.getenv("RS_CLAW_TOOL_MODE", "auto")).lower()
    if m in ("native", "json"):
        return m
    try:
        return "native" if litellm.supports_function_calling(model=model) else "json"
    except Exception:
        return "json"


async def _agent_loop(model: str, st: _State, mode: str, max_turns: int, out: dict[str, Any], allow_fallback: bool) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_rs_claw_system_prompt(mode)},
        {"role": "user", "content": f"User query:\n{st.query}"}]
    tools = meta_tool_specs() if mode == "native" else None
    for turn in range(1, max_turns + 1):
        out["turns"] = turn
        # kw: dict[str, Any] = dict(model=model, messages=messages, temperature=0, max_tokens=8000,
        #                           num_retries=3, timeout=300)
        kw: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "num_retries": 3,
            "timeout": 300,
        }
        if "gemini-4" in model or "gemini-3" in model:
            kw["temperature"] = 1.0
            kw["reasoning_effort"] = "low"   # or "medium" for deeper planning
            kw["max_tokens"] = 16384
        elif "gpt-oss" in model:
            kw["temperature"] = 0
            kw["reasoning_effort"] = "low"
            kw["max_tokens"] = 5000
        elif "nemotron" in model:
            kw["temperature"] = 0.6
            kw["max_tokens"] = 16384
        else:
            kw["temperature"] = 0
            kw["max_tokens"] = 8000

        if tools:
            kw.update(tools=tools, tool_choice="auto")
        else:
            kw["response_format"] = {"type": "json_object"}

        try:
            #r = await litellm.acompletion(**kw)
            r = None
            for attempt in range(4):
                try:
                    r = await litellm.acompletion(**kw)
                    break
                except litellm.RateLimitError:
                    if attempt == 3:
                         raise
                    await asyncio.sleep(25 * (attempt + 1))
        except Exception as e:
        # if tools:
        #     kw.update(tools=tools, tool_choice="auto")
        # else:
        #     kw["response_format"] = {"type": "json_object"}
        # try:
        #     r = await litellm.acompletion(**kw)
        #except Exception as e:
            if turn == 1 and mode == "native" and allow_fallback and re.search(r"tool|function", str(e), re.I):
                raise _ToolsUnsupported() from e
            st.error = f"api_error: {type(e).__name__}: {e}"
            return
        _account(out, r)
        msg = r.choices[0].message
        content, tcs = msg.content or "", (getattr(msg, "tool_calls", None) or [])
        if mode == "native" and tcs:
            messages.append({"role": "assistant", "content": content, "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}} for tc in tcs]})
            for tc in tcs:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                    obs = _dispatch(st, tc.function.name, args, turn)
                except ValueError as e:
                    obs = f"Error: could not parse arguments: {e}"
                    st.traj.append({"turn": turn, "action": tc.function.name, "arguments": None, "ok": False,
                                    "obs_chars": len(obs)})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": obs})
                if st.done:
                    return
            continue
        # text path: JSON-action mode, or a native-capable model that answered in plain text
        action = _parse_action(content)
        messages.append({"role": "assistant", "content": content})
        if action is None:
            obs = ('Invalid reply. Respond with exactly one meta-tool call (skill, doc, call, filelist, answer); '
                   'the final plan must be submitted through answer(response).')
            st.traj.append({"turn": turn, "action": None, "arguments": _short(content, 200), "ok": False,
                            "obs_chars": len(obs)})
        else:
            obs = _dispatch(st, action[0], action[1], turn)
        messages.append({"role": "user", "content": f"Observation:\n{obs}"})
        if st.done:
            return
    st.error = f"max_turns_exceeded({max_turns})"


async def run_rs_claw_planner(model: str, query: str, max_turns: int = 20, max_repairs: int = 1,
                              tool_mode: str | None = None) -> dict[str, Any]:
    """RS-Claw agent loop. Never raises; returns the same keys as run_planner() plus trajectory metadata.

    attempts = number of answer() submissions; turns = number of LLM calls.
    tool_mode: 'native' (LiteLLM tools=...), 'json' (JSON-action prompt) or None/'auto'
    (native if LiteLLM reports function-calling support, else json; env RS_CLAW_TOOL_MODE overrides).
    """
    out: dict[str, Any] = {
        "model": model, "strategy": "rs_claw", "plan": None, "raw_response": None, "error": None, "attempts": 0,
        "latency_s": 0.0, "total_tokens": 0, "cost_usd": None, "turns": 0, "tool_mode": None,
        "skills_explored": [], "tools_unlocked": [], "plan_tools_not_unlocked": [], "trajectory": []}
    t0 = time.time()
    try:
        rs_claw_assets()
        mode = _pick_tool_mode(model, tool_mode)
        auto = (tool_mode or os.getenv("RS_CLAW_TOOL_MODE", "auto")).lower() == "auto"
        st = _State(query, max_repairs)
        try:
            await _agent_loop(model, st, mode, max_turns, out, allow_fallback=auto)
        except _ToolsUnsupported:  # provider rejected native tools on turn 1 -> restart in JSON-action mode
            mode, st = "json", _State(query, max_repairs)
            out["total_tokens"], out["turns"] = 0, 0
            await _agent_loop(model, st, mode, max_turns, out, allow_fallback=False)
        out["tool_mode"] = mode
        out["plan"] = st.plan
        out["error"] = None if st.plan else (st.error or "no_answer")
        if st.raw_answer is not None:
            out["raw_response"] = st.raw_answer if isinstance(st.raw_answer, str) else json.dumps(st.raw_answer)
        out["attempts"] = st.answer_attempts
        out["skills_explored"], out["tools_unlocked"], out["trajectory"] = st.skills, sorted(st.unlocked), st.traj
        if st.plan:
            unlocked = {canonical_tool_name(u) for u in st.unlocked}
            used = {canonical_tool_name(tc["tool"]) for s in st.plan["steps"] for tc in s["tools_used"]}
            out["plan_tools_not_unlocked"] = sorted(used - unlocked)  # informational; not scored
    except Exception as e:  # keep N stable no matter what
        out["error"] = f"rs_claw_error: {type(e).__name__}: {e}"
    out["latency_s"] = round(time.time() - t0, 2)
    return out


def make_planner_task(model: str, strategy: str = "single", save_raw: bool = True):
    """Langfuse experiment task for one candidate model. strategy: 'single' (full registry in prompt) | 'rs_claw'."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")

    async def planner_task(*, item, **kwargs):
        inp = item["input"] if isinstance(item, dict) else item.input
        meta = (item["metadata"] if isinstance(item, dict) else item.metadata) or {}
        try:
            run = run_rs_claw_planner if strategy == "rs_claw" else run_planner
            out = await run(model, inp["query"])
        except Exception as e:
            out = {"model": model, "plan": None, "raw_response": None, "error": f"task_error: {type(e).__name__}: {e}",
                   "attempts": 0, "latency_s": 0.0, "total_tokens": 0, "cost_usd": None}
        out["strategy"], out["case_id"] = strategy, meta.get("case_id")
        if save_raw:
            d = RESULTS_DIR / "raw" / f"{slug(model)}__{strategy}"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{out['case_id']}.json").write_text(json.dumps(out, indent=2))
        return out
    planner_task.__name__ = f"planner[{model}|{strategy}]"
    return planner_task