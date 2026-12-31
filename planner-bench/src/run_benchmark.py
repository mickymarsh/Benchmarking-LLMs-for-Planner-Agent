"""Run the Planner benchmark through Langfuse experiments and export an offline leaderboard.

  uv run python src/run_benchmark.py --pilot                       # first model only (single-shot baseline)
  uv run python src/run_benchmark.py --pilot --strategy rs_claw    # same model with progressive tool discovery
  uv run python src/run_benchmark.py                               # all models in models.txt
  uv run python src/run_benchmark.py --leaderboard-only            # rebuild tables from results/scores/
"""
from __future__ import annotations

import argparse
import csv
import json
import time

from langfuse import get_client

from config import DEFAULT_DATASET, EXPERIMENT_NAME, RESULTS_DIR, ROOT, STRATEGIES, judge_model, slug
from evaluators import make_item_evaluator, s_planner_run_evaluator
from planner import make_planner_task
from upload_dataset import upload

SCORES_DIR = RESULTS_DIR / "scores"


def load_models(arg: str | None) -> list[str]:
    if arg:
        return [m.strip() for m in arg.split(",") if m.strip()]
    lines = (ROOT / "models.txt").read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]


def run_model(lf, dataset, model: str, args, judge: str) -> dict:
    strategy = args.strategy
    run_name = f"{'pilot-' if args.pilot else ''}{slug(model)}-{strategy}-{time.strftime('%Y%m%d-%H%M%S')}"
    res = dataset.run_experiment(
        name=EXPERIMENT_NAME, run_name=run_name,
        description=f"Planner Auto Mode benchmark: {model} [{strategy}]",
        task=make_planner_task(model, strategy=strategy),
        evaluators=[make_item_evaluator(judge, args.order_mode)],
        run_evaluators=[s_planner_run_evaluator],
        max_concurrency=args.concurrency,
        metadata={"model": model, "strategy": strategy, "judge_model": judge, "order_mode": args.order_mode},
    )
    items = []
    for r in res.item_results:
        meta = (r.item.get("metadata") if isinstance(r.item, dict) else r.item.metadata) or {}
        out = r.output if isinstance(r.output, dict) else {}
        items.append({"case_id": meta.get("case_id"), "latency_s": out.get("latency_s"), "cost_usd": out.get("cost_usd"),
                      "total_tokens": out.get("total_tokens"), "error": out.get("error"),
                      "turns": out.get("turns"), "n_unlocked": len(out.get("tools_unlocked") or []),
                      "evaluations": [{"name": e.name, "value": e.value, "comment": e.comment} for e in r.evaluations]})
    summary = {"model": model, "strategy": strategy, "run_name": run_name, "judge_model": judge, "order_mode": args.order_mode,
               "url": getattr(res, "dataset_run_url", None) or getattr(res, "experiment_url", None),
               "run_evaluations": [{"name": e.name, "value": e.value, "comment": e.comment} for e in res.run_evaluations],
               "items": items}
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    (SCORES_DIR / f"{slug(model)}__{strategy}.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_leaderboard() -> None:
    rows, long_rows = [], []
    for f in sorted(SCORES_DIR.glob("*.json")):
        s = json.loads(f.read_text())
        ev = {e["name"]: e["value"] for e in s["run_evaluations"]}
        for it in s["items"]:
            for e in it["evaluations"]:
                long_rows.append({"model": s["model"], "strategy": s.get("strategy", "single"), "case_id": it["case_id"], "metric": e["name"], "value": e["value"]})
        lat = [i["latency_s"] for i in s["items"] if i.get("latency_s") is not None]
        cost = [i["cost_usd"] for i in s["items"] if i.get("cost_usd") is not None]
        tok = [i["total_tokens"] for i in s["items"] if i.get("total_tokens")]
        turns = [i["turns"] for i in s["items"] if i.get("turns")]
        strategy = s.get("strategy", "single")  # score files written before --strategy existed are baseline runs
        g = lambda k: round(ev.get(k, float("nan")), 4)
        rows.append({"model": s["model"], "strategy": strategy, "S_planner": g("S_planner"), "S_planner_clamped": g("S_planner_clamped"),
                     "prep_norm": g("prep_norm_mean"), "rep_norm": g("rep_norm_mean"), "qc_norm": g("qc_norm_mean"),
                     "mean_hallucination": round(sum(ev.get(f"{p}_hallucination_mean", 0) for p in ("prep", "rep", "qc")) / 3, 3),
                     "parse_failures": int(ev.get("plan_parse_failures", 0)), "judge_errors": int(ev.get("judge_errors_total", 0)),
                     "n_scored": int(ev.get("n_items_scored", 0)), "avg_latency_s": round(sum(lat) / len(lat), 1) if lat else "",
                     "avg_tokens": round(sum(tok) / len(tok)) if tok else "", "avg_turns": round(sum(turns) / len(turns), 1) if turns else "",
                     "total_cost_usd": round(sum(cost), 4) if cost else "", "judge": s["judge_model"],
                     "order_mode": s["order_mode"], "run": s["run_name"], "url": s.get("url") or ""})
    if not rows:
        print("No scores found in results/scores/")
        return
    rows.sort(key=lambda r: -(r["S_planner"] if r["S_planner"] == r["S_planner"] else -9))
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "leaderboard.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(RESULTS_DIR / "per_item_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "strategy", "case_id", "metric", "value"])
        w.writeheader(); w.writerows(long_rows)
    cols = ["model", "strategy", "S_planner", "S_planner_clamped", "prep_norm", "rep_norm", "qc_norm", "mean_hallucination",
            "parse_failures", "judge_errors", "n_scored", "avg_latency_s", "avg_tokens", "avg_turns", "total_cost_usd"]
    md = ["# Planner Agent (Auto Mode) leaderboard", "",
          f"Judge: `{rows[0]['judge']}` · order mode: `{rows[0]['order_mode']}` · "
          "S_planner range [-0.5, 1.0]; clamped variant in [0, 1].", "",
          "| rank | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    md += [f"| {i} | " + " | ".join(str(r[c]) for c in cols) + " |" for i, r in enumerate(rows, 1)]
    (RESULTS_DIR / "leaderboard.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="run only the first model (cheap smoke test)")
    ap.add_argument("--models", help="comma-separated LiteLLM model ids (default: models.txt)")
    ap.add_argument("--strategy", choices=list(STRATEGIES), default="single",
                    help="single = full registry in the prompt (baseline); rs_claw = progressive skill->doc->call->answer discovery")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--order-mode", choices=["dataflow", "listed"], default="dataflow")
    ap.add_argument("--leaderboard-only", action="store_true", help="rebuild results/leaderboard.* from saved scores")
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()
    if args.leaderboard_only:
        return build_leaderboard()
    models = load_models(args.models)
    if args.pilot:
        models = models[:1]
    judge = judge_model()
    lf = get_client()
    try:
        if not args.skip_upload:
            upload(args.dataset)
        dataset = lf.get_dataset(args.dataset)
        for m in models:
            print(f"\n=== {m} [{args.strategy}] ===")
            s = run_model(lf, dataset, m, args, judge)
            print({e["name"]: round(e["value"], 3) for e in s["run_evaluations"] if e["name"].startswith("S_")}, s["url"] or "")
        build_leaderboard()
    finally:
        lf.flush()
        lf.shutdown()


if __name__ == "__main__":
    main()