"""Paths and environment (loaded once, before any Langfuse/LiteLLM client is created)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results_all_02"
GT_PATH = Path(os.getenv("GT_PATH", DATA_DIR / "planner_bm_gt.json"))
RS_CLAW_DIR = Path(os.getenv("RS_CLAW_DIR", DATA_DIR / "rs_claw"))
RS_CLAW_FILES = {
    "meta_tools": "meta_tools.json",
    "skills_summary": "skills_summary.json",
    "tool_catalog": "tool_catalog.json",
    "tool_docs": "tool_docs.json",
    "data_structures": "data_structures.json",
}
STRATEGIES = ("single", "rs_claw")
DEFAULT_DATASET = "planner-agent-auto-benchmark"
EXPERIMENT_NAME = "planner-auto-benchmark"


def registry_path() -> Path:
    """First existing of tool_registry.json / tools_registry_2.json / tools_registry.json in data/."""
    if os.getenv("TOOLS_REGISTRY_PATH"):
        return Path(os.environ["TOOLS_REGISTRY_PATH"])
    for name in ("tool_registry.json", "tools_registry_2.json", "tools_registry.json"):
        if (DATA_DIR / name).exists():
            return DATA_DIR / name
    raise FileNotFoundError("Put tool_registry.json into data/")


def rs_claw_paths() -> dict[str, Path]:
    """The 5 compiled RS-Claw layers (files are not required to exist for the 'single' strategy)."""
    return {k: RS_CLAW_DIR / v for k, v in RS_CLAW_FILES.items()}


def judge_model() -> str:
    m = os.getenv("JUDGE_MODEL")
    if not m:
        raise RuntimeError("JUDGE_MODEL is not set (see .env.example)")
    return m


def slug(model: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in model)