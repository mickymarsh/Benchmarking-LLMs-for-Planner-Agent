"""Frozen MCP tool registry: vocabulary, stage->dimension attribution, parameter validation."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from config import registry_path, rs_claw_paths

DIMS = ("prep", "rep", "qc")
DIM_STAGE = {"prep": "preprocessing", "rep": "representation_learning", "qc": "qc"}
STAGE_DIM = {v: k for k, v in DIM_STAGE.items()}
# Registry 'stage' -> rubric dimension. Explainability tools (e.g. cluster_report) are scored under QC,
# because the ground truth lists them there (case_03).
REGISTRY_STAGE_DIM = {"preprocessing": "prep", "model_selection": "rep", "qc": "qc", "explainability": "qc"}

# Data structures that are pure I/O containers: valid names (never hallucinations) but neutral in F1.
# QCConfig, QCResult and LatentQCConfig are scored because the GT lists them as expected plan entries.
NEUTRAL_DATA_STRUCTURES = {
    "Spectrum", "PCAResult", "TMT131Result", "PVCAResult", "EntropyResult",
    "SilhouetteResult", "LatentData", "ToolResult", "LatentQCResult",
}
DATA_STRUCTURE_DIM = {"Spectrum": "prep", "LatentData": "rep"}  # all others -> qc

# RS-Claw skill kits (the prefix of 'kit.tool_name' ids) and their rubric dimension.
KIT_DIM = {"preprocessing": "prep", "qc_pre_embedding": "qc", "qc_post_embedding": "qc",
           "representation_models": "rep", "explainability": "qc"}
KITS = tuple(KIT_DIM)
# RS-Claw docs use CamelCase names for the embedding models; the registry/GT use snake_case.
# ('Spectrum2Vec' already resolves because lookups are case-insensitive.)
NAME_ALIASES = {"SpecVAE": "spec_vae", "VanillaAE": "vanilla_ae", "PeakToPeak": "peak_to_peak",
                "Spectrum2Vec": "spectrum2vec"}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    dim: str
    kind: str  # tool | datastruct
    props: dict[str, dict[str, Any]] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    description: str = ""
    output: str = ""
    category: str = ""
    neutral: bool = False


def normalize_name(raw: str) -> str:
    s = re.sub(r"\s+", "", str(raw))
    s = re.sub(r"\(\s*\)$", "", s)
    return s.rstrip(".,;:").lower()


class Registry:
    def __init__(self, path=None):
        data = json.load(open(path or registry_path()))
        self.specs: dict[str, ToolSpec] = {}
        for t in data["tools"]:
            sch = t.get("inputSchema", {})
            self.specs[t["name"]] = ToolSpec(
                t["name"], REGISTRY_STAGE_DIM[t["stage"]], "tool", sch.get("properties", {}),
                tuple(sch.get("required", [])), t.get("description", ""), t.get("output", ""),
                t.get("category", ""))
        for n, ds in data.get("data_structures", {}).items():
            self.specs[n] = ToolSpec(
                n, DATA_STRUCTURE_DIM.get(n, "qc"), "datastruct",
                {k: {"annotation": v} for k, v in ds["fields"].items()}, (),
                ds.get("description", ""), neutral=n in NEUTRAL_DATA_STRUCTURES)
        self.data_structures = data.get("data_structures", {})
        self._add_rs_claw_data_structures()
        self._lower = {normalize_name(n): n for n in self.specs}
        self._lower.update({normalize_name(a): c for a, c in NAME_ALIASES.items() if c in self.specs})
        self._merge_rs_claw_doc_params()

    def _add_rs_claw_data_structures(self) -> None:
        """Data structures that exist only in RS-Claw's data_structures.json (RawSpectrum, RawPSM):
        valid names (never hallucinations) but neutral in F1."""
        f = rs_claw_paths()["data_structures"]
        if not f.exists():
            return
        for n, ds in json.load(open(f)).items():
            if n not in self.specs:
                self.specs[n] = ToolSpec(
                    n, KIT_DIM.get(ds.get("kit"), "qc"), "datastruct",
                    {k: {"annotation": v} for k, v in ds.get("fields", {}).items()}, (),
                    ds.get("description", ""), neutral=True)

    def _merge_rs_claw_doc_params(self) -> None:
        """Parameter keys documented by RS-Claw but absent from the registry become valid keys too
        (e.g. extract_assay_type / create_spectrum document `file_name`, the registry says `file_path`),
        so a planner that follows the docs is not flagged as hallucinating."""
        f = rs_claw_paths()["tool_docs"]
        if not f.exists():
            return
        for d in json.load(open(f)).values():
            spec = self.specs.get(self.resolve(d["name"]) or "")
            if spec is None or spec.kind != "tool":
                continue
            for k, info in d.get("inputs", {}).items():
                spec.props.setdefault(k, {"annotation": info.get("type", "any")})

    def resolve(self, raw: str, qualify_prefix: str | None = None) -> str | None:
        """Case-insensitive canonical lookup. qualify_prefix lets GT short names (run_pvca) resolve."""
        key = normalize_name(raw)
        if key in self._lower:
            return self._lower[key]
        for kit in KITS:  # RS-Claw ids: 'preprocessing.find_files' -> 'find_files'
            if key.startswith(kit + ".") and key[len(kit) + 1:] in self._lower:
                return self._lower[key[len(kit) + 1:]]
        if qualify_prefix and normalize_name(qualify_prefix + "." + raw) in self._lower:
            return self._lower[normalize_name(qualify_prefix + "." + raw)]
        return None

    def tools_in_dim(self, dim: str) -> list[str]:
        return [n for n, s in self.specs.items() if s.dim == dim]


@lru_cache(maxsize=1)
def get_registry() -> Registry:
    return Registry()


def canonical_tool_name(raw: str) -> str:
    """Canonical registry name for any spelling ('preprocessing.find_files', 'SpecVAE', 'LatentSpaceQC.run_all()').
    Unknown names keep their text minus a known kit prefix, so they still count as invented tools."""
    name = str(raw).strip()
    hit = get_registry().resolve(name)
    if hit:
        return hit
    for kit in KITS:
        if name.lower().startswith(kit + "."):
            return name[len(kit) + 1:]
    return name


# ---------- value validation (hallucination: invalid enum / type) ----------
_JSON_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, (list, tuple)),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def _annotation_ok(value: Any, ann: str) -> bool:
    """Loose check of Python-annotation strings used by data-structure fields."""
    parts = [p.strip() for p in ann.split("|")]
    for p in parts:
        base = p.split("[")[0].strip().lower()
        if base == "none" and value is None:
            return True
        if base in ("int",) and _JSON_TYPES["integer"](value):
            return True
        if base == "float" and _JSON_TYPES["number"](value):
            return True
        if base in ("str", "path") and isinstance(value, str):
            return True
        if base == "bool" and isinstance(value, bool):
            return True
        if base in ("tuple", "list") and isinstance(value, (list, tuple)):
            return True
        if base == "dict" and isinstance(value, dict):
            return True
        if base not in ("none", "int", "float", "str", "path", "bool", "tuple", "list", "dict"):
            return True  # unknown annotation -> do not penalize
    return False


def value_issue(spec: ToolSpec, key: str, value: Any) -> str | None:
    p = spec.props.get(key)
    if p is None:
        return None
    if "annotation" in p:
        return None if _annotation_ok(value, p["annotation"]) else f"{key}: type != {p['annotation']}"
    if "enum" in p and isinstance(value, str) and value not in p["enum"]:
        return f"{key}={value!r} not in enum {p['enum']}"
    types = p.get("type")
    if types:
        types = [types] if isinstance(types, str) else types
        if not any(_JSON_TYPES.get(t, lambda v: True)(value) for t in types):
            return f"{key}: {type(value).__name__} not in {types}"
    return None