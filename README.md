# Planner Agent (Auto Mode) benchmark — Langfuse + LiteLLM

Benchmarks LLMs as the proteomics **Planner Agent** (preprocessing → representation → QC) against 5 ground-truth
cases, scored with the rubric in the evaluation PDF (hallucination, tool & parameter F1, reasoning quality, order),
logged to **Langfuse**, with an offline leaderboard in `results/`.

Two planning **strategies** can be compared side by side:

| strategy | how the planner sees the tools | when to use |
|---|---|---|
| `single` (default) | the entire tool registry is injected into one system prompt; one JSON answer | baseline; simplest |
| `rs_claw` | **progressive tool discovery** (RS-Claw): starts with only a skill summary, then `skill → doc → call → answer` | avoids prompt bloat / free-tier TPM limits |

## Project layout
```
data/
  planner_bm_gt.json          ground truth (5 cases)
  tool_registry.json          frozen MCP tool schemas (96 tools incl. 4 embedding models, 12 data structures)
  planner_response_format.json  reference example of the response format
  rs_claw/                    the 5 RS-Claw layers (needed only for --strategy rs_claw)
    meta_tools.json  skills_summary.json  tool_catalog.json  tool_docs.json  data_structures.json
src/
  config.py  schemas.py  registry.py  planner.py  evaluators.py  upload_dataset.py  run_benchmark.py
tests/test_evaluators.py      offline unit tests
models.txt                    candidate models, one LiteLLM id per line
results/                      raw outputs, scores, leaderboards (created by runs)
```

## Setup
```bash
uv sync
cp .env.example .env     # fill in the keys below
```
`.env`:
```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
OPENROUTER_API_KEY=sk-or-...
JUDGE_MODEL=openrouter/<vendor>/<model>     # one fixed judge for Reasoning Quality
```
Edit `models.txt` (LiteLLM ids such as `openrouter/<vendor>/<model>`) and **verify the slugs exist** before running.

Optional environment variables:

| variable | purpose |
|---|---|
| `RS_CLAW_TOOL_MODE` | `auto` (default), `native` or `json` — see "Tool-calling modes" |
| `RS_CLAW_DIR` | folder with the 5 RS-Claw files (default `data/rs_claw`) |
| `TOOLS_REGISTRY_PATH` | override the registry file (default: first of `tool_registry.json`, `tools_registry_2.json`, `tools_registry.json` in `data/`) |
| `GT_PATH` | override the ground-truth file |

## Run
```bash
uv run python src/upload_dataset.py                          # idempotent upsert of the GT into Langfuse

uv run python src/run_benchmark.py --pilot                   # first model in models.txt, baseline strategy
uv run python src/run_benchmark.py --pilot --strategy rs_claw   # same model, RS-Claw strategy

uv run python src/run_benchmark.py                           # all models, baseline
uv run python src/run_benchmark.py --strategy rs_claw        # all models, RS-Claw
uv run python src/run_benchmark.py --models openrouter/a/b,openrouter/c/d --strategy rs_claw

uv run python src/run_benchmark.py --leaderboard-only        # rebuild tables from saved scores (no API calls)
uv run pytest                                                # offline unit tests
```
Other flags: `--concurrency N` (default 5; lower it on rate-limited free tiers), `--order-mode {dataflow,listed}`,
`--dataset NAME`, `--skip-upload`.

Run both strategies for the same models, then open `results/leaderboard.md` (or the Langfuse dataset runs) to compare.

## RS-Claw strategy (progressive tool discovery)
1. **Start ($V_1 = \emptyset$):** the system prompt holds only the *Skill Summary Layer*, the `PlannerResponse` schema and the
   rules; the five meta-tools (`skill`, `doc`, `call`, `filelist`, `answer`) come from `meta_tools.json`.
2. `skill(skill_name)` → the brief catalog of one branch (`tool_catalog.json`). Does **not** unlock anything.
3. `doc(tool_id)` (`kit.tool_name`) → full documentation from `tool_docs.json` plus the data structures it references
   (`data_structures.json`); **unlocks** the tool.
4. `call(tool_id, arguments)` — offline benchmark, nothing is executed. Rejected unless the tool was unlocked via `doc()`;
   otherwise returns a "planning mode" notice. `filelist` returns paths mentioned in the query or an illustrative listing.
5. `answer(response)` validates against the same strict `PlannerResponse` model used for scoring. On failure the error is
   returned to the model; up to `max_repairs` (default 1) retries. The loop is capped at `max_turns` (default 20).
   Both are arguments of `run_rs_claw_planner()` in `src/planner.py`.

**Name normalization.** The plan may contain `kit.tool_name` ids or the RS-Claw CamelCase model names. They are normalized
to the canonical registry names before scoring (`preprocessing.find_files` → `find_files`,
`qc_post_embedding.LatentSpaceQC.run_all` → `LatentSpaceQC.run_all`, `SpecVAE` → `spec_vae`, `PeakToPeak` → `peak_to_peak`),
so the evaluators never see false hallucinations from naming. Genuinely unknown tools still count as invented.

**Tool-calling modes.** `auto` uses native function calling (`tools=`) when LiteLLM reports support for the model and
otherwise a JSON-action prompt (`{"action": ..., "arguments": ...}` each turn). If a provider rejects tools on the first turn,
the run restarts automatically in JSON mode. Force a mode with `RS_CLAW_TOOL_MODE=native|json`.

**Saved trajectory.** `results/raw/<model>__rs_claw/<case>.json` contains the plan plus `turns`, `attempts`
(= `answer()` submissions), `tool_mode`, `skills_explored`, `tools_unlocked`, a per-turn `trajectory`, `latency_s`,
`total_tokens`, `cost_usd`, and `plan_tools_not_unlocked` (informational only — **not scored**).

**Token note.** The first-turn prompt is roughly 5x smaller than the baseline prompt (about 6k vs 32k characters on the
current data), but the conversation history is resent every turn, so total tokens depend on how many docs the model opens.
`rs_claw` makes several requests per case, so requests-per-minute limits can matter even when tokens-per-minute improve.

## Keeping the data files in sync
`registry.py` validates plans against `tool_registry.json` (the source of truth). The RS-Claw docs must agree with it:
same parameter keys, `required` flags and enums. Current alignments:
- `extract_assay_type` / `create_spectrum` take `file_path` (not `file_name`).
- The four embedding models take a required `input_data`.
- Model descriptions in `tool_docs.json` are copied verbatim from the registry so both strategies see identical selection guidance.

Safety nets in `registry.py` (additive, active only if the RS-Claw files exist): parameter keys documented in `tool_docs.json`
but absent from the registry are also accepted, and `RawSpectrum` / `RawPSM` (only in `data_structures.json`) are valid, neutral names.

## Outputs
```
results/raw/<model>__<strategy>/<case>.json     raw planner output per case
results/scores/<model>__<strategy>.json         all per-item and run-level scores
results/leaderboard.csv | leaderboard.md        one row per model x strategy, sorted by S_planner
results/per_item_scores.csv                     long format: model, strategy, case, metric, value
```
Leaderboard columns include `S_planner`, `S_planner_clamped`, per-dimension means, mean hallucination, parse failures,
judge errors, `n_scored`, `avg_latency_s`, `avg_tokens`, `avg_turns`, `total_cost_usd`. Score files written before
`--strategy` existed are treated as `single`.

**Langfuse score names:** `{prep,rep,qc}_{hallucination,tool_selection,reasoning,order,raw_score,norm_score}`
(`rep_order` never exists; `qc_order` only when the GT has `w4=1`), `item_mean_norm_score`, `plan_parse_failed`, `judge_errors`;
run level: `S_planner`, `S_planner_clamped`, `{prep,rep,qc}_norm_mean`, per-metric means, `plan_parse_failures`,
`judge_errors_total`, `n_items_scored`. Run names and metadata include model, strategy, judge and order mode.

## Scoring (rubric implementation)
Per dimension: `S_raw = w1·tool + w2·reasoning + w3·hallucination + w4·order`, normalized by `S_max = 2(w1+w2+w4)`;
`S_planner` is the mean over the 3 dimensions and all cases (range [-0.5, 1.0]; clamped variant in [0, 1]).
Hallucination, tool/parameter F1 and order are deterministic Python checks; reasoning is graded by the fixed judge
(`JUDGE_MODEL`) with structured output (`justification` before `score`).

## Interpretation choices you should review (they change scores)
1. **Order constraints are derived.** The GT has no `order_critical` field. Default `--order-mode dataflow` uses minimal
   data-flow rules among GT-critical tools (find_files < open_maybe_gzip < load_spectra < filters; spectrum-level filters <
   peak-level edits; get_reporter_channels < remove_reporter_ions; for `w4=1`: QCConfig < QCResult < plots, all pre-embedding
   QC < remove_reporter_ions < post-embedding QC, embedding < post QC). `--order-mode listed` enforces every pair in GT listing
   order (stricter). Constraints with a missing tool count as unsatisfied. See `order_constraints()` in `src/evaluators.py`.
   Execution order is the topological order of `depends_on`, then `tools_used` order inside a step.
2. **Moderate tools are neutral** in F1 (never a false positive, never required). The planner never sees critical/moderate labels.
3. **Data structures as plan entries.** `QCConfig`, `QCResult`, `LatentQCConfig` are scored plan entries (the GT lists them).
   Pure I/O types (Spectrum, PCAResult, LatentData, ToolResult, LatentQCResult, RawSpectrum, RawPSM, ...) are valid but neutral.
4. **Dimension attribution** is by registry stage (embedding models → representation; explainability tools such as
   `cluster_report` → QC). Invented tool names are attributed by the step's declared `stage`.
5. **Parameter checks.** GT valued parameters (e.g. `num_batches=12`) must match in `args`; key-only parameters must appear in
   `args` or `inputs`. Any mismatch when F1 = 1 gives +1. Optional GT extension: `outputs.<dim>.required_params`.
6. **Hallucination** checks `args` and `inputs` keys against the registry, and enum/type of `args` values.
   Tool names are matched case-insensitively.
7. **Strict output.** The plan must match the Pydantic schema (extra fields rejected). Failures score 0 but the case stays in N.
   Judge failures score 0 and are counted in `judge_errors_total`.
8. Tasks and evaluators are `async` (LiteLLM `acompletion`), so cases run concurrently.

## Ground-truth issues to fix before trusting results
- **`binned_peak` no longer exists.** The registry's embedding models are `spec_vae`, `vanilla_ae`, `peak_to_peak`,
  `spectrum2vec`. If your GT still names `binned_peak` (cases 01–04), update it (e.g. `sed -i 's/binned_peak/spectrum2vec/g' data/planner_bm_gt.json`)
  or every correct plan will miss a critical tool. Consider listing defensible alternatives (e.g. `spec_vae`, `vanilla_ae`) as `moderate`.
- case_03 asks about a TMT **11**-plex but its section headers say `label="tmt10"` (its reasoning says `tmt11`).
- case_03 / case_05 reasoning text contains broken fragments that the judge reads.

## Testing
`uv run pytest` runs offline tests for GT parsing, hallucination, F1, order, normalization bounds and prompt construction
(no network). The RS-Claw loop has no committed unit tests yet; use `--pilot --strategy rs_claw` as the first live check and
inspect `results/raw/<model>__rs_claw/*.json` (`trajectory`, `error`).

## Troubleshooting
- `RS-Claw files missing` → put all 5 JSON files in `data/rs_claw/` (or set `RS_CLAW_DIR`).
- `max_turns_exceeded` / `no_answer` in a raw file → the model never called `answer()`; try `RS_CLAW_TOOL_MODE=json` or a stronger model.
- Rate-limit errors → lower `--concurrency`; remember RS-Claw sends several requests per case.
- Registry JSON fails to parse → make sure no stray text (e.g. `[cite: ...]`) was pasted after the closing brace.