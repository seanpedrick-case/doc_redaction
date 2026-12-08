# Eval gold cases

Each **gold case** is a directory of reference artifacts (PDF, instructions, ideal review CSV, OCR gold, policy lists, etc.).

**Benchmark audit:** run `python agent-redact/eval/run_benchmark_suite.py --audit-only` to refresh [`BENCHMARK_GOLD_AUDIT.md`](BENCHMARK_GOLD_AUDIT.md) (which cases have `ideal_review_file.csv`, `app_eval_settings.json`, etc.).

**Git:** only `example_smoke/` and `example_live/` (plus this README) are tracked for CI. Add a new `!agent-redact/eval/gold/<case_id>/` pair in the repo `.gitignore` if you intentionally want another case in GitHub. All other directories under `gold/` stay local (including PDFs).

```text
gold/<case_id>/
  input.pdf                 # source document (full agent runs)
  instructions.txt          # user redaction requirements (Gradio instruction box)
  ideal_review_file.csv     # gold boxes (utf-8-sig) — geometry tier (core spans derived at score time)
  agent_review_file.csv     # optional: recorded agent output for offline compare
  must_redact.txt           # gold phrases: extraction target + application gate
  must_not_redact.txt       # optional gold must-not phrases
  expected_deny_list.txt    # optional gold doc_redact deny_list (extraction)
  tool_args.json            # recorded tool_calls (deny_list / must_*) for extraction eval
  ocr_results_with_words.csv  # policy gate + gold OCR compare (run vs this file)
  redacted.pdf              # optional post-apply deliverable
  manifest.json             # case_id, input_pdf, input_pdf_sha256, instructions_sha256, ocr_method, pii_method, …
  app_eval_settings.json    # main-app benchmark: entities, deny/allow, text_extraction_method, pii_identification_method, pii_llm_model (LLM-route PII model), chosen_local_ocr_model, chosen_ocr_model (VLM / inference-server / hybrid second-pass model, e.g. hybrid-paddle-vlm, hybrid-paddle-inference-server), app_config_path (optional)
```

## Benchmark surfaces: the folder-name suffix decides

`run_benchmark_suite.py` assigns cases to surfaces **purely by folder name** (no env var; the suffix is `AGENTIC_CASE_SUFFIX = "_agentic"` in [`../benchmark_cases.py`](../benchmark_cases.py)):

- `<case_id>_agentic` → runs on the **agent** and **harness** surfaces only (needs `instructions.txt` + input PDF + `ideal_review_file.csv`); the **main** surface skips it.
- any other name → runs on the **main** surface only (needs input PDF + `ideal_review_file.csv` + `app_eval_settings.json`); agent/harness skip it.

So rename a folder to end in `_agentic` to move it to the agentic legs. Verify with `python agent-redact/eval/run_benchmark_suite.py --list-cases` (prints `agentic=` and per-surface readiness) or `--audit-only` for [`BENCHMARK_GOLD_AUDIT.md`](BENCHMARK_GOLD_AUDIT.md). Which surfaces actually execute is then chosen with `--surfaces agent,main,harness` (default `agent,main`). Details: [../README.md](../README.md) §"Standardized benchmark suite".

**Gold phrase lists** (`must_redact.txt`, etc.) serve two roles:

1. **Application** — [`run_policy_gate.py`](../run_policy_gate.py) scores the agent review CSV against these lists.  
2. **Extraction** — [`compare_policy_lists.py`](../compare_policy_lists.py) scores whether the agent’s tool args matched the same lists.

In the **agent** Gradio app, users type free-form `instructions.txt` content; the agent must derive tool args. Offline eval uses curated `.txt` files so scoring is not self-graded.

## Main app (entity / deny-list UI)

When `APP_EVAL_ENABLED=1` on the **main** redaction app ([`app.py`](../../../app.py)), each **Extract text and redact document** / **Redact document** run derives canonical bullets from the UI (entities, deny/allow, extract-only flag) via [`derive_app_eval_instructions.py`](../derive_app_eval_instructions.py). Gold auto-match uses the **same** PDF + `instructions.txt` rules as agent eval.

Authoring workflow:

1. Configure the main app (entities, deny list, OCR/PII).
2. `python agent-redact/eval/print_derived_app_instructions.py --entities PERSON,ADDRESS --deny "Mr Smith"` → paste into `instructions.txt`.
3. Bless `ideal_review_file.csv`, `ocr_results_with_words.csv`, `must_redact.txt` (include deny phrases and document-specific terms), optional `expected_deny_list.txt`.
4. `python agent-redact/eval/update_gold_manifest_hashes.py --gold agent-redact/eval/gold/<case_id>`
5. Re-run with the same UI settings; outputs score under `{output_dir}/eval/run_<ts>/` and optionally `eval/runs/app_*` when `APP_EVAL_MIRROR_RUNS=1`.

Synthetic `tool_args.json` is generated from UI settings for **policy extraction** compare (no LLM).

### App.py Gradio examples (scaffold)

Ten cases mirroring `SHOW_EXAMPLES` and `SHOW_DIFFICULT_OCR_EXAMPLES` in [`app.py`](../../../app.py) live under `gold/show_ex_*` and `gold/difficult_ocr_*`. Regenerate scaffolds with:

```bash
python agent-redact/eval/scaffold_app_show_example_gold.py
```

See [`APP_SHOW_EXAMPLES_INDEX.md`](APP_SHOW_EXAMPLES_INDEX.md). Each folder includes `instructions.txt`, `manifest.json`, `app_eval_settings.json`, and **partial** `must_redact.txt` (deny terms, LLM literals, optional bootstrap from shipped `example_outputs/*review_file.csv`, entity heuristics). Deny-list cases also get `expected_deny_list.txt`. Add `ideal_review_file.csv` and `ocr_results_with_words.csv` locally, then:

```bash
python agent-redact/eval/update_gold_manifest_hashes.py agent-redact/eval/gold/<case_id>
```

After editing a case PDF or `instructions.txt`, refresh manifest hashes:

```bash
python agent-redact/eval/update_gold_manifest_hashes.py agent-redact/eval/gold/<case_id>
```

## Auto-match (Gradio)

When `AGENT_EVAL_AUTO_GOLD=1`, **Start redaction task** matches the session PDF and redaction requirements to **exactly one** case under `AGENT_EVAL_GOLD_ROOT` (default `agent-redact/eval/gold`):

| Tier | PDF | Instructions |
|------|-----|----------------|
| **Strict** | SHA-256 equals gold PDF or `manifest.json` `input_pdf_sha256` | Normalized text equals gold `instructions.txt` or `instructions_sha256` |
| **Soft** | Upload basename matches gold PDF / `input_pdf` | Every non-empty gold instruction line appears in user text (case-insensitive), or whitespace-collapsed equality |

`AGENT_EVAL_GOLD_MATCH_MODE`: `strict_only`, `soft_only`, or `strict_then_soft` (default).

No unique match → post-run eval **skips gold-tied gates/metrics** (no fallback to `AGENT_EVAL_GOLD`).

Legacy: `AGENT_EVAL_AUTO_GOLD=0` and `AGENT_EVAL_GOLD=<case_dir>` scores every completed task against that case.

`tool_args.json` shape:

```json
{
  "tool_calls": [
    {"tool": "doc_redact", "args": {"deny_list": ["…"]}},
    {"tool": "verify_coverage", "args": {"must_redact": ["…"], "must_not_redact": ["…"]}}
  ]
}
```

See parent [README.md](../README.md) (§2 policy gate, §2b policy extraction).

`example_smoke/` is a **synthetic** sample (no PDF) for unit tests and CLI `--gates-only` checks.

## Rescore a previous run against gold

To re-evaluate **existing** run outputs (no agent or redaction) against a gold case, use [`rescore_run.py`](../rescore_run.py):

```bash
python agent-redact/eval/rescore_run.py \
  --run-dir agent-redact/eval/runs/bench_<suite>/agent/<case_id> \
  --gold agent-redact/eval/gold/<case_id>
```

**Required in `--run-dir`:** a `*_review_file.csv` (prefer `agent_review_file.csv`) and an `*ocr_results_with_words*.csv`. Optional: `tool_args.json`, `redacted.pdf`, prior meta / `eval_summary.json`.

**Writes** (default: new folder `eval/runs/rescore_<case_id>_<timestamp>/`):

- Deterministic gate JSON (`policy_gate.json`, `gold_geometry.json`, `ocr_gold.json`, …)
- `eval_summary.json` with `run_source=rescore`
- One row appended to [`../outputs/eval_run_summary.csv`](../outputs/eval_run_summary.csv)

Useful flags: `--in-place` (overwrite the run folder), `--out-dir <path>`, `--no-deepeval` (gates only), `--no-csv`, `--fail-on-qa`. Omit `--gold` only when the run’s meta already has a resolvable `gold_case` path.

DeepEval tool/task metrics run by default when `requirements_agent_eval.txt` / judge env are available; without them those metrics skip and policy/geometry still score.

Narrower alternatives (not a full rescore): `--gates-only` on [`run_agent_regression.py`](../run_agent_regression.py) (fixture/workspace discovery; no `eval_summary` / DeepEval); [`refresh_eval_geometry.py`](../refresh_eval_geometry.py) (geometry + CSV rebuild only).
