"""Idempotently upload planner_bm_gt.json to Langfuse (stable item ids -> re-running upserts)."""
from __future__ import annotations

import argparse
import json

from langfuse import get_client

from config import DEFAULT_DATASET, GT_PATH
from evaluators import parse_gt_case


def upload(dataset_name: str = DEFAULT_DATASET, path=GT_PATH) -> int:
    cases = json.load(open(path))
    for c in cases:  # fail early if GT names do not resolve against the registry
        g = parse_gt_case(c["outputs"], c["id"])
        if g.unknown_names:
            raise SystemExit(f"{c['id']}: GT names not in registry: {g.unknown_names}")
    lf = get_client()
    try:
        lf.get_dataset(dataset_name)
    except Exception:
        lf.create_dataset(name=dataset_name, description="Planner Agent (Auto Mode) ground-truth benchmark",
                          metadata={"source": str(path.name if hasattr(path, 'name') else path)})
    for c in cases:
        lf.create_dataset_item(dataset_name=dataset_name, id=f"{dataset_name}:{c['id']}", input=c["inputs"],
                               expected_output=c["outputs"], metadata={"case_id": c["id"]})
    lf.flush()
    return len(cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    a = ap.parse_args()
    print(f"Uploaded/updated {upload(a.dataset)} items in dataset '{a.dataset}'")
