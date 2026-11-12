# Audit of the report

The audit followed the review protocol in `docs/PROMPTING.md`: two Haiku workers,
read-only, each given the material and a fixed checklist but not the author's
own assessment. The author (the orchestrator) then checked every finding,
applied the fixes below, and verified each fix directly. The fixes were not
sent back to the workers for a second independent pass.

## Numbers

Every number in `report/README.md` was extracted with the sentence it sits in
and the files that sentence cites: 323 numbers in 13 chunks of at most 25
(`report/audit_items/chunk_01.json` to `chunk_13.json`, extracted from the
report as audited). One worker checked each against its cited file, quoting the
source value before judging, and wrote one verdict per number
(`report/audit_items/results/numbers_chunk_01.json` to `numbers_chunk_13.json`;
33 tool calls, all 13 chunks loaded).

| Verdict | Count |
| --- | --- |
| exact | 123 |
| rounded (matches at the report's precision) | 189 |
| mismatch | 1 |
| not found in the cited file | 10 |
| total | 323 |

No accuracy in the report disagreed with its file. All eleven flagged items
were correct values with an incomplete or wrong citation:

| Items | Finding | Fix | Verified against |
| --- | --- | --- | --- |
| 36 | "12 epochs" cited `src/kws/configs.py`, whose default is 30; 12 is set by the queue items | Sentence now says so and cites the run record | `results/runs/sweep/tcn_w48_s0/record.json`: epochs 12 |
| 44 to 47 | Dilations 1, 2, 4, 8 not in `results/model_budgets.csv` | Cites `src/kws/models.py` | `d = 2**i` for `i` in `range(depth)`, depth 4 |
| 113 | "12 epochs" in the ablation paragraph cited only the ablation table | Cites the ablation run record | `results/runs/ablation/tcn_w48_s0/record.json`: epochs 12 |
| 152, 153 | Flash and RAM budgets not in the quantization record | Cites `docs/BUDGET.md` and `src/kws/budget.py` | `64 * 1024` and `32 * 1024` bytes |
| 210 | "4,890" mixed clips not in the robustness metadata | Cites `results/robustness_corrected.csv` | column `n` = 4890 in every row |
| 211 | Demo model "seed 1" not in `scripts/demo_mic.py` | Cites `results/demo_log_2.txt` | "model tcn_w48 seed 1" |
| 274 | "64-channel" not in `results/eval_corrected.csv` | Appendix row cites `results/model_budgets.csv` | baseline width 64 |

Other worker notes and what was done with them:

- `docs/BUDGET.md` said 0.58 x 168e6 x 0.020 = 1.95 million "rounded to 2.0
  million"; the product is 1.9488 million. The document now says the project
  rounds 1.9488 million up to a 2.0 million budget. The budget constant in the
  code is unchanged.
- The report's 11-class identity claim could not be checked from one CSV
  column. The table has one column because `scripts/eval_corrected.py` stops if
  the two values differ; the sentence now cites that script.
- "Speech-level input began at 0.9 seconds" depended on an unstated threshold;
  the sentence now states it (one-second RMS above 0.01).
- In the corrected quantization records, `record_test_acc_float` is the
  original-set accuracy copied from the run record; the corrected float accuracy
  is `ptq.test.acc_float`, which is what the report quotes. Left as is and noted
  here.
- For seed 0, the clean post-training-quantization accuracy in
  `results/robustness_corrected.csv` (0.930266) differs from its quantization
  record (0.930061) by one clip of 4,890. The robustness features were computed
  on the laptop and the quantization record's on a cluster CPU node, so the
  likely cause is floating-point differences in the front end between the two
  machines (inference; not tested). Both round to 0.930.

## Figures

A second worker reviewed all nine figures against the checklist
`{axis_labels, units, legend, every_seed_visible, caption_agrees, verdict}`,
comparing plotted values with their data files (16 tool calls, all figures and
data files loaded). It found no data mismatch; every seed was plotted wherever
seeds exist. Eight of nine figures failed on labeling, layout, or privacy:

| Figure | Finding | Fix |
| --- | --- | --- |
| `data_class_histogram.pdf` | Title said all silence comes from training recordings, untrue for corrected validation and test | Regenerated as `data_class_histogram_corrected.pdf` with the split-specific source; the original kept for the record |
| `data_keyword_examples.pdf` | Top-row time labels collided with the bottom row | More vertical space between rows |
| `sweep.pdf` | Did not say it uses the leaked test set; tick labels overlapped; a label ran into the legend | Title names the original, superseded test set; minor tick labels removed; legend moved below the panels |
| `sweep_corrected.pdf` | Title did not say corrected; same layout problems | Title names the corrected test set; same layout fixes |
| `ablation.pdf` | Did not say it uses the leaked test set; y-axes had no unit | Title names the original test set; axes say "(fraction)" |
| `ablation_corrected.pdf` | Y-axes had no unit | Axes say "(fraction)" |
| `robustness_corrected.pdf` | The silence panel's rise read as robustness | Note on the panel that silence and the added noise share the two held-out recordings; title names the corrected test set and no longer claims robustness |
| `demo.png` | Showed the scratch-directory path, including the account name, in the replay log text, because it was rendered before the logs were redacted | Re-rendered from the redacted log; the path now reads `$TMPDIR/replay_keywords.wav` |
| `demo_2.png` | Passed | None |

Each regenerated figure was viewed after regeneration. Regenerating the ablation
figures rewrote `results/ablation.csv` byte-identically.

## Not resolved by this audit

- The earlier, unredacted `figures/demo.png` remains in unpushed commits from
  1645495 onward; the account name is in its pixels, which a text search of the
  history does not find.
- `BRIEF.md` in the pushed commit 95ae65f contains the account name.
- `CLAUDE.md` still says the project "references no other research project,
  lab, paper, or repository", while the report now cites the dataset paper as
  its license requires.
