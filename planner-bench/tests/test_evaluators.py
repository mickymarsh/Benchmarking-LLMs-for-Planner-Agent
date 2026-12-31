import json
from pathlib import Path

import pytest

import evaluators as ev
from registry import get_registry
from schemas import PlannerResponse

ROOT = Path(__file__).resolve().parent.parent
GT = {c["id"]: c for c in json.load(open(ROOT / "data/planner_bm_gt.json"))}
_DUMMY = {"int": 5, "float": 1.0, "str": "x", "bool": True, "tuple": ["a"], "path": "x"}


def oracle(case_id, pre_before_remove=True):
    """Plan built from the GT critical lists; QC-pre goes before remove_reporter_ions."""
    reg, g = get_registry(), ev.parse_gt_case(GT[case_id]["outputs"], case_id)

    def call(i, name, params):
        spec, args = reg.specs[name], {}
        for k, v in params.items():
            ann = spec.props[k].get("annotation", "str").split("|")[0].split("[")[0].strip().lower()
            args[k] = v if v is not None else _DUMMY.get(ann, "x")
            if isinstance(args[k], tuple):
                args[k] = list(args[k])
        return {"id": f"{i}", "tool": name, "args": args, "inputs": {}, "outputs": []}

    prep = list(g.dims["prep"].critical)
    k = prep.index("remove_reporter_ions")
    pre = [call(f"Q{i}", n, g.dims["qc"].critical[n]) for i, n in enumerate(g.qc_pre, 1)]
    post = [call(f"Q{i + 20}", n, g.dims["qc"].critical[n]) for i, n in enumerate(g.qc_post, 1)]
    P = [call(f"P{i}", n, g.dims["prep"].critical[n]) for i, n in enumerate(prep, 1)]
    rep = [call("R1", next(iter(g.dims["rep"].critical)), {})]
    steps = []
    def add(stage, tools):
        if tools:
            steps.append({"step_id": f"step_{len(steps)+1}", "stage": stage,
                          "depends_on": [steps[-1]["step_id"]] if steps else [], "subtask": stage,
                          "tools_used": tools, "step_rationale": "because"})
    if pre_before_remove:
        add("preprocessing", P[:k]); add("qc", pre); add("preprocessing", P[k:])
    else:
        add("preprocessing", P); add("qc", pre)
    add("representation_learning", rep); add("qc", post)
    return PlannerResponse.model_validate({"plan_rationale": "x", "steps": steps})


def score(plan, case_id, mode="dataflow"):
    reg, g = get_registry(), ev.parse_gt_case(GT[case_id]["outputs"], case_id)
    calls = ev.linearize(plan)
    res = {}
    for d in ("prep", "rep", "qc"):
        res[d] = {"hall": ev.hallucination_score(calls, d)[0], "tool": ev.tool_selection(calls, g.dims[d], d),
                  "order": ev.order_score(calls, ev.order_constraints(g, d, mode)) if (d == "prep" or (d == "qc" and g.w4)) else None}
    return res


@pytest.mark.parametrize("cid", list(GT))
@pytest.mark.parametrize("mode", ["dataflow", "listed"])
def test_oracle_is_perfect(cid, mode):
    r = score(oracle(cid), cid, mode)
    for d in r:
        assert r[d]["hall"] == 0, (d, r[d])
        assert r[d]["tool"]["score"] == 2, (d, r[d]["tool"])
        if r[d]["order"]:
            assert r[d]["order"]["score"] == 2, (d, r[d]["order"])


@pytest.mark.parametrize("cid", list(GT))
def test_gt_names_resolve(cid):
    assert ev.parse_gt_case(GT[cid]["outputs"]).unknown_names == []


def test_pre_qc_after_reporter_removal_violates_order():
    r = score(oracle("case_01", pre_before_remove=False), "case_01")
    assert r["qc"]["order"]["score"] < 2 and any("remove_reporter_ions" in v for v in r["qc"]["order"]["violated"])


def test_moderate_is_neutral_and_fp_penalized():
    p = oracle("case_03").model_dump()
    p["steps"][-1]["tools_used"].append({"id": "Q99", "tool": "LatentSpaceQC.run_pvca"})   # moderate -> neutral
    assert score(PlannerResponse.model_validate(p), "case_03")["qc"]["tool"]["score"] == 2
    p["steps"][-1]["tools_used"].append({"id": "Q98", "tool": "plot_intra_batch"})          # not in GT -> FP
    assert score(PlannerResponse.model_validate(p), "case_03")["qc"]["tool"]["score"] == 1


def test_hallucinations():
    p = oracle("case_01").model_dump()
    p["steps"][0]["tools_used"][0]["args"] = {"bogus_key": 1}
    assert score(PlannerResponse.model_validate(p), "case_01")["prep"]["hall"] == -1
    p["steps"][0]["tools_used"].append({"id": "P98", "tool": "filter_spectra"})
    assert score(PlannerResponse.model_validate(p), "case_01")["prep"]["hall"] == -2
    q = oracle("case_01").model_dump()
    q["steps"][0]["tools_used"].append({"id": "P97", "tool": "normalize_intensity", "args": {"method": "sqrt"}})  # invalid enum
    assert score(PlannerResponse.model_validate(q), "case_01")["prep"]["hall"] == -1


def test_param_mismatch_gives_B():
    p = oracle("case_01").model_dump()
    for s in p["steps"]:
        for t in s["tools_used"]:
            if t["tool"] == "QCConfig":
                t["args"]["num_batches"] = 10
    assert score(PlannerResponse.model_validate(p), "case_01")["qc"]["tool"]["score"] == 1


def test_wrong_representation_model_is_zero():
    p = oracle("case_05").model_dump()
    p["steps"][-2]["tools_used"][0]["tool"] = "spectrum2vec"
    assert score(PlannerResponse.model_validate(p), "case_05")["rep"]["tool"]["score"] == 0


def test_topological_order_uses_depends_on():
    p = {"plan_rationale": "x", "steps": [
        {"step_id": "b", "stage": "qc", "depends_on": ["a"], "subtask": "", "step_rationale": "", "tools_used": [{"id": "Q1", "tool": "QCResult"}]},
        {"step_id": "a", "stage": "qc", "depends_on": [], "subtask": "", "step_rationale": "", "tools_used": [{"id": "Q0", "tool": "QCConfig"}]}]}
    assert [c.canon for c in ev.linearize(PlannerResponse.model_validate(p))] == ["QCConfig", "QCResult"]


def test_normalization_bounds():
    assert ev.raw_to_norm(1, 2, 2, 0, 2)[2] == 1.0
    assert ev.raw_to_norm(0, 0, 0, -2, 0)[2] == -0.5
    assert round(ev.raw_to_norm(1, 0, 0, -2, 0)[2], 2) == -0.33


def test_response_format_example_validates():
    PlannerResponse.model_validate(json.load(open(ROOT / "data/planner_response_format.json")))


def test_prompt_builds_without_gt_leak():
    from planner import build_system_prompt
    s = build_system_prompt()
    assert "critical" not in s.lower().replace("critical/moderate", "") and len(s) < 120_000
