# Suggested `ideal_review_file.csv` revision

Draft file: [`ideal_review_file.suggested.csv`](ideal_review_file.suggested.csv) (15 rows vs 27 in the current ideal).

## Design rules

1. **One box per redaction intent** — no stacked PII rows on the same span (`Dr` + `Dr David R.` + `David R.` → keep **`Dr David R.`** only).
2. **Phrase-level CUSTOM** for instruction-driven spans (`Hyde's lab`, `Hyde lab`, universities, `Lauren Lilley`) — drop overlapping **`PERSON`** / **`TITLES`** fragments on the same coordinates.
3. **Normalize display text** — e.g. `--Lauren Lilley` → `Lauren Lilley` (signature dash is OCR noise, not a separate target).

Policy gate (`must_redact.txt`) is unchanged; all removed rows were geometric duplicates of covered text.

## Row-level changes (current → suggested)

| Remove (page, text, label) | Keep instead |
|----------------------------|--------------|
| p1 `Dr` (TITLES) | p1 `Dr David R.` (TITLES - PERSON) |
| p1 `David R.` (PERSON) | same |
| p1 `Hyde's` (PERSON) | p1 `Hyde's lab` (CUSTOM) |
| p1 `Hyde` (PERSON) ×2 | p1 `Hyde lab` (CUSTOM) ×2 |
| p1 `Dr` (TITLES) | p1 `Dr Poss` (TITLES - PERSON) |
| p1 `Poss` (PERSON) | same |
| *(repeat the same six removals for the second email block on p1)* | |
| p1 `--Lauren Lilley` (PERSON) | p1 `Lauren Lilley` (CUSTOM) |
| p2 `--Lauren Lilley` (PERSON) | p2 `Lauren Lilley` (CUSTOM) |

**Kept unchanged:** all `University of Notre Dame` CUSTOM rows (three on p1).

## Geometry vs latest agent run (`gradio_pnofp535_20261104_142940`)

| Gold file | Gold rows | Recall | Precision | F1 |
|-----------|-----------|--------|-----------|-----|
| Current ideal | 27 | 0.67 | 0.93 | 0.78 |
| Suggested ideal | 15 | 0.60 | 0.38 | 0.47 |

Recall on **suggested** gold still misses **six** boxes — all **`Hyde's lab` / `Hyde lab`** phrases where the agent only boxed **`Hyde` / `Hyde's`** (~60–65% containment). That is a real agent box-width gap, not duplicate-row noise.

Precision drops because the agent CSV still has **29** rows (extra `Dr`, split Hyde, duplicate PERSON/CUSTOM). Simplified gold does not remove those agent rows — it only stops penalizing *missing duplicate gold* rows.

**After adopting suggested gold**, expect:

- Fewer **false** recall misses from `Dr` vs `Dr David R.` matcher clashes.
- Remaining geometry work: agent (or gold policy) must agree whether lab phrases require **full-width CUSTOM** boxes or **Hyde-only** boxes are acceptable (policy already passes).

## How to apply

```powershell
cd agent-redact\eval\gold\example_emails_to_professor_agentic
Copy-Item ideal_review_file.csv ideal_review_file.csv.bak
Copy-Item ideal_review_file.suggested.csv ideal_review_file.csv
python ..\..\update_gold_manifest_hashes.py --gold .
```

Re-run policy gate + `compare_review_csvs` on a blessed agent CSV before locking CI thresholds.
