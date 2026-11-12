# Working notes

Read after any context reset, together with `CLAUDE.md`. Newest decisions are
appended at the end of each section; nothing is deleted, only marked superseded.

## Current phase

Stopped on 2026-11-11 at about 19:50 local time at the parent session's
request: the user is restarting the project as phase-by-phase sessions with
their own prompts, so the one-shot run of `BRIEF.md` ended after Phase 0 was
committed and pushed and while Phase 1 and Phase 2 code was written and
tested locally but not committed. See "Hand-over" at the end of this file.

## Status by phase

| Phase | State | Check |
| --- | --- | --- |
| 0 Protocol, scaffold, access | complete, pushed (95ae65f) | pytest 6 passed, ruff clean, inventory and PROMPTING.md exist |
| 1 Data and features | code written and tested on synthetic data; real-data job running on klone | pending on the real subset |
| 2 Baseline | code written and tested on CPU (training loop, exact resume, schema); nothing trained | pending |
| 3 Architecture sweep | not started | |
| 4 Quantization and budget | not started | |
| 5 Robustness | not started | |
| 6 Ablation | not started | |
| 7 Live demo | not started | |
| 8 Report and audit | not started | |

## Decisions

- D0.1 Local environment is a plain `venv` at `.venv/` (gitignored) created
  from the conda base interpreter, not a conda environment. Reason: avoids the
  conda solver and channel terms-of-service prompts, and `pip freeze` gives an
  exact lock to pin in `pyproject.toml`.
- D0.2 Feature extraction is implemented in this package with `torch.stft` and
  a mel filterbank built in NumPy, rather than through torchaudio. Reason: the
  microphone demo must run the exact same arithmetic as training, and owning
  the pipeline removes a heavy dependency whose I/O API has been unstable.
- D0.3 Audio I/O uses `soundfile`; configs are JSON, not YAML. Reason: fewer
  dependencies, and JSON hashes canonically for the run records.
- D0.4 Commit author metadata comes from the user's global git configuration.
  The no-personal-names invariant applies to repository content (files, prose,
  paths), not to git's own author fields, which belong to the account owner.

- D0.5 Cluster storage goes under `/gscratch/scrubbed/$USER/edge-kws`, not
  the group's `/gscratch/stf`. Reason: the group allocation is at 98 percent of
  bytes and 95 percent of files with other users writing; a full file system
  would fail jobs mid-run. Scrubbed purges files after 21 days without access;
  everything there is regenerable and run records sync back into `results/`.
- D0.6 Remote Python is a standalone CPython 3.11 managed by `uv` under the
  project tools directory, with the venv at `$KWS_ROOT/venv`. Reason: the login
  node's Python is 3.6.8, there is no conda, and other groups' modules are not
  this project's to depend on. `scripts/setup_remote.sh` is idempotent.
- D0.7 Jobs run on `ckpt-all` with `--requeue` and exclude the P100 nodes
  `z[3005-3006]`. Reason: the account's own GPU partitions were fully occupied
  at inventory time, and current torch CUDA wheels do not include compute
  capability 6.0 kernels. RTX 2080 Ti nodes lack bfloat16, so the training
  loop falls back to float16 with dynamic loss scaling and records the choice.

## Open problems

- (Resolved 2026-11-11) The shared SSH connection to klone was absent at the
  start of Phase 0 (batch-mode check returned "Permission denied"); the user
  authenticated in their own terminal and the connection has been live since.

## Subagent findings

### Phase 0.1, prompting protocol (two Haiku workers, read-only)

- Worker A (prompting best practices and the Haiku 5.5 guide; 6 tool calls)
  returned 18 cited records. Key items: explicit instructions and stated
  output formats; motivation behind rules; XML tags; 3 to 5 examples when
  examples are used; long documents above the query with quotes first;
  parallel tool calls; Haiku low effort skips searches and checks; give the
  date when a search tool is present and avoid blanket search instructions;
  Haiku is trained to resist injection through tool results. Action: all of
  these became numbered rules in `docs/PROMPTING.md`; examples were replaced
  by schemas plus at most one example record (a recorded decision).
- Worker B (multi-agent system post, context-engineering post, Claude Code
  best practices; 7 of 12 tool calls) returned 24 records. The two
  engineering posts came back through a fetch summarizer, so their quotes are
  recorded as medium confidence; the best-practices quotes were checked
  against saved page text. Key items: objective, output format, sources, and
  boundaries per worker; effort scale of 1 agent with 3 to 10 calls for
  lookups and 2 to 4 agents with 10 to 15 calls for comparisons; workers
  return condensed summaries and lightweight references; notes persisted
  outside the context window; recall-first compaction; pass/fail checks and
  evidence over claims; `CLAUDE.md` kept short. Action: the effort table,
  output-schema conventions, and context-management policy in
  `docs/PROMPTING.md`; confidence caveat recorded in that document's sources
  table.

### Phase 1.1, dataset facts (two Haiku workers, read-only)

- Worker C (paper, TFDS catalog, TensorFlow example sources; 11 tool calls)
  returned 16 records. Confirmed: license CC BY 4.0 (paper text); canonical
  URL `http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz`
  (paper reference list); ten target words; `validation_list.txt` and
  `testing_list.txt` define the splits; unknown and silence default to 10
  percent each in the example (flag defaults); time shift 100 ms, background
  frequency 0.8, background volume up to 0.1; noise from the archive's own
  `_background_noise_` folder. Corrected: the archive size is listed as 2.37
  GiB by the TFDS catalog (the paper's 2.7 GB figure is not version-specific).
  Not found: any published checksum (the TFDS checksum file returned 404).
  Action: the manifest records the measured byte count and SHA-256 and quotes
  the TFDS size as the only published figure; license and URL are stored in
  `results/data_manifest.json` with their sources.
- Worker D (raw `input_data.py`; 5 tool calls) quoted the silence recipe:
  silence examples mute the foreground and mix background noise at a volume
  drawn uniformly from 0 to 1; ordinary examples mix noise at a volume uniform
  in [0, 0.1] with probability 0.8; the time shift is drawn with
  `np.random.randint(-time_shift, time_shift)`. Action: `kws.data` renders
  silence as one second of a training noise file times a gain uniform in
  [0, 1]. Training augmentation follows the brief instead of the example for
  the noise level: a target SNR uniform in [0, 20] dB rather than a volume, so
  the noise level is interpretable and independent of file loudness (D1.3).

## Phase 1 decisions

- D1.1 Held-out noise files for the robustness evaluation: `exercise_bike.wav`
  and `running_tap.wav`. Reason: both are real recordings with distinct
  spectra (periodic mechanical versus broadband water), which makes the test
  about unseen real noise; the two synthetic files (white, pink) stay in
  training where their broad spectral coverage helps most. The held-out files
  are never used for silence rendering, augmentation, or the clean test set.
- D1.2 Unknown and silence counts are each `ceil(0.10 x keyword clips)` per
  split, sampled with a NumPy generator seeded from (seed, split index).
  Reason: the TensorFlow example default, which makes each of the twelve
  classes about one twelfth of each split.
- D1.3 Training augmentation: time shift uniform in [-100, 100] ms with zero
  fill, then background noise from the four training files with probability
  0.8 at a per-clip SNR uniform in [0, 20] dB, both in the waveform domain
  before the front end. Clips with near-zero energy (gain-zero silence) skip
  noise mixing because their SNR is undefined.
- D1.4 Front end: 512-point FFT over a 480-sample Hann window, 40 HTK mel
  filters from 20 Hz to 4 kHz, natural log with offset 1e-6; MFCC-10 is the
  orthonormal DCT-II of the 40 log-mel bins, coefficients 0 to 9. The signal
  is zero-padded by 16 samples on each side so a 1 s clip gives exactly 98
  frames. Features are standardized by a single scalar mean and standard
  deviation measured on the training split, so the normalization folds into
  the int8 input scale on a device.
- D1.5 The full split definition (about 100k items) lives on gscratch and is
  reproducible from `kws.data.build_splits(root, seed=0)`; the repository
  commits `results/splits_summary.json` with the counts and the SHA-256 of
  the full file.
- D1.6 The dataset vocabulary contains two first-name words among the
  twenty-five non-target words. They appear only as data labels in the
  manifest's word counts, which must stay truthful; no person is named.

### Phase 2.2 (brought forward), published reference numbers (one Haiku worker)

- Worker E (Hello Edge and CMSIS-NN PDFs, 5 tool calls, 15 records). Hello
  Edge DS-CNN S: 94.4 percent, 38.6 KB memory for 8-bit weights and
  activations (not a parameter count), 5.4M operations, where operations are
  "the total number of multiplications and additions"; S class budget 80 KB
  and 6 MOps at 10 inferences per second; input 49 frames by 40 MFCC in the
  general description (the small models' exact feature setting is not in the
  extracted text). CMSIS-NN: 24.7M ops in 99.1 ms on a NUCLEO-F746ZG
  (Cortex-M7, 216 MHz), "about 249 MOps per second". Not found: an explicit
  statement that one MAC is two operations in either paper. Action:
  `docs/BUDGET.md` derives the 2.0M-MAC budget from 249 MOps/s at two
  operations per MAC (checked by reproducing the DS-CNN S count) at a 168 MHz
  Cortex-M4F, states the 100 MHz sensitivity, and marks the budget as an
  estimate. The DS-CNN S comparison in Phase 2.2 will note the input geometry
  difference (49 x 10 or 49 x 40 MFCC versus this project's 98 x 40 log-mel).

## Phase 2 decisions

- D2.1 MAC budget 2.0 million per inference, flash 64 kB, RAM 32 kB; see
  `docs/BUDGET.md`. Reason: the brief fixes flash and RAM; the MAC figure is
  derived from CMSIS-NN's measured throughput and is the only defensible
  published basis found.
- D2.2 Baseline architecture: the published DS-CNN S geometry (64 channels,
  10 x 4 stride-2 stem, four depthwise-separable blocks) on this project's
  98 x 40 log-mel input, with stride 2 in the first block so the feature map
  is 25 x 10. At 7.2M MACs and about 63 kB of stem activations it exceeds the
  MAC and RAM budgets; it is the literature reference, not a candidate. The
  sweep's `dscnn` widths 16, 24, and 32 bracket the MAC budget (1.03M, 1.73M,
  2.57M).
- D2.3 Families share one skeleton (stem, blocks, global average pool,
  linear) and have no residual connections, so the inference graph is a
  chain of convolutions and the peak activation is the largest input plus
  output of one layer. Reason: keeps the ONNX int8 graph to operators that
  fuse into QLinearConv, and makes the RAM accounting exact.

## Hand-over (2026-11-11)

### What exists locally (uncommitted on top of 95ae65f)

- `src/kws/features.py` (log-mel and MFCC front end, 98 x 40 framing),
  `data.py` (scan, twelve-class splits, silence rendering), `cache.py`
  (int16 waveform and float16 feature caches), `models.py` (dscnn, cnn2d,
  tcn families; BatchNorm folding), `budget.py` (MAC, flash, RAM counters and
  the 2.0M-MAC budget), `augment.py` (time shift, SNR-based noise mixing),
  `configs.py` (baseline, 9 sweep configs, 7 ablation variants), `records.py`
  and `results/schema.json` (run record schema), `train.py` (AdamW, warmup
  plus cosine, label smoothing, bf16 or fp16 fallback, per-epoch checkpoint
  with exact resume, test on the best-validation weights).
- Scripts: `download_data.py`, `make_subset.py`, `build_splits.py`,
  `cache_features.py`, `fig_data.py`, `train.py`, `make_jobs.py`,
  `aggregate.py`, `fig_curves.py`, `budget_table.py`; `slurm/prepare_data.sbatch`
  and `slurm/train_array.sbatch`; job lists in `slurm/jobs/`.
- `docs/BUDGET.md` (budget derivation), `results/model_budgets.csv` (static
  costs of all ten configurations), `results/cluster_inventory.md` now with the
  remote environment freeze appended.
- All 43 tests pass locally (`python -m pytest -q`: 39 passed, 4 skipped
  because `data/subset` is not present yet); `ruff check` is clean.
- `scripts/sync.sh` now writes `.git_commit` (hash, with `-dirty` when the tree
  has uncommitted changes) into the mirror so run records carry the commit.

### What exists on the cluster

- Project tree `/gscratch/scrubbed/$USER/edge-kws` with `env.sh`, a Python
  3.12.16 venv (torch 2.15.0+cu132, pinned stack), and the repository mirror
  synced from the dirty tree at commit 95ae65f. Disk: about 12 GB (tools and
  uv cache 8.6 GB, data 3.3 GB and growing).
- Job 43162824 (`kws-data`, CPU, partition ckpt, 3 h limit, requeue) was
  running at hand-over: the archive downloaded as 2,428,923,189 bytes with
  SHA-256 af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58
  (measured; the TFDS catalog's 2.37 GiB is the only published figure), and
  extraction had started. When it finishes it leaves `data_manifest.json`,
  `subset_manifest.json`, `splits_summary.json`, `cache_meta.json`, and
  `disk_usage.txt` under `$KWS_RUNS_DIR/data/`, the 2,000-clip subset under
  `$KWS_DATA_DIR/subset/`, and the caches under `$KWS_CACHE_DIR/logmel40/`.
  `scancel 43162824` stops it if the restart does not want it.
- The GPU probe of the cu132 torch build (job 43162853, a 5-minute srun on
  ckpt-all) had not started at hand-over. Its local ssh client was stopped,
  and an attempt to `scancel` it was blocked by the session's permission
  settings, so it may still be pending; if it runs it exits within seconds.
  The CUDA build has not yet been exercised on a GPU node.

### What was not done

- No training job was submitted; nothing after Phase 0 was committed or
  pushed. The Phase 1 check (`pytest tests/test_data.py` on the real subset,
  the two data figures) has not been run.

### Suggested next steps for the phase-by-phase restart

1. `scripts/pull_results.sh data` to fetch the data manifests into
   `results/data/`; rsync the remote `data/subset` to local `data/subset`;
   run `python -m pytest -q tests/test_data.py` and
   `python scripts/fig_data.py --summary results/data/splits_summary.json --subset data/subset --out figures`.
2. Commit Phase 1, then verify torch.cuda on a non-P100 node before the
   baseline: `sbatch --array=0-4 slurm/train_array.sbatch baseline slurm/jobs/baseline.txt`.


## Restart session 1 (2026-11-11)

- D2.4 Training goes through a directory work queue drained by long-lived GPU
  workers (`scripts/worker.py`, `slurm/worker.sbatch`) instead of one job per
  run. Reason: the account's own GPU partitions are full and every `ckpt-all`
  submission waits in the queue; two workers with a 2.5-hour limit and
  `--requeue` pay that wait once. Queue at `$KWS_ROOT/queue/{pending,running,
  done,failed}`; items claimed by atomic rename in file-name order; a requeued
  job resumes the items tagged with its own job id, and items of jobs no
  longer in `squeue` are reclaimed. `touch $KWS_ROOT/queue/STOP` drains the
  workers after their current item. Workers return their item to `pending/`
  and exit with 8 minutes of walltime left.
- Worker jobs 43164636 and 43164637 submitted (ckpt-all, one GPU, P100 nodes
  excluded). The queue head is `000_cuda_probe.json` (`scripts/cuda_probe.py`),
  whose record lands at `$KWS_RUNS_DIR/probe/cuda_probe_<jobid>/record.json`.
  The old one-off probe 43162853 is still pending and is now redundant.

### Restart review of the Phase 1 and 2 code (one Haiku worker plus the orchestrator)

- Worker F (code review of `data.py`, `features.py`, `augment.py`, `cache.py`
  against the D1.1 to D1.4 specification; 10 tool calls, all sources loaded)
  returned four findings and confirmed the rest of the specification: list-file
  splits, held-out noise excluded everywhere, (seed, split) generator, ceil
  counts, silence gain, zero-fill shift, SNR gain with the near-zero skip, 98
  frames, mel partition of unity, orthonormal DCT, int16 and float16 caches.
  - major, `train.py`: normalization statistics came from the first
    `stats_clips` (4096) training clips. Confirmed and worse than stated: the
    cache is in split-definition order, grouped by word, so the prefix was
    almost entirely one word with no silence. Fixed: `stats_clips` is now null
    by default and the statistics use every training clip (D1.4), matching
    `train_mean` in the cache's `meta.json`; an integer value takes a
    fixed-seed random subset, never a prefix.
  - major, `cache.py`: a partial feature rebuild with a different front-end
    config left stale splits described by the new config. Confirmed. Fixed:
    such a rebuild now raises; test added.
  - nit, `train.py`: epoch-order and augmentation seeds collided across run
    seeds 500 apart. Fixed with `SeedSequence((seed, epoch, stream))`.
  - nit, `data.py`: hidden directories were scanned as words. Fixed: names
    starting with a dot are skipped.
- Orchestrator review of the training loop against the training specification
  (AdamW with decoupled decay, warmup plus cosine, label smoothing 0.1, bf16 or
  fp16 with dynamic loss scaling, gradient clipping, checkpoint-restart,
  per-epoch CSV, schema-validated record). Met as written: AdamW with decay on
  weight tensors only, linear warmup then cosine to zero, smoothing 0.1 on the
  training loss (validation and test loss are unsmoothed cross-entropy),
  clipping at norm 5 after unscaling, atomic per-epoch checkpoints with RNG
  state, record with config hash, commit, job id, node, GPU, and wall time
  validated against `results/schema.json`. Defects found and fixed:
  - `torch.cuda.is_bf16_supported()` returns True when bf16 is only emulated
    (checked in the installed torch 2.15 source), so RTX 2080 Ti nodes would
    have trained in slow emulated bf16 rather than fp16 with loss scaling.
    `auto` now requires compute capability 8.0 or later; an explicit `bf16`
    on an older GPU raises.
  - A preemption after a log row was appended but before the checkpoint was
    saved left a duplicate epoch row on resume. The log is now rewritten on
    resume to the rows the checkpoint covers; the resume test covers it.
  - `git_commit` read the `.git_commit` marker that `sync.sh` leaves in the
    laptop checkout, so local runs recorded the hash of the last sync. It now
    reads git whenever `.git` exists and the marker only on the mirror.
  - `--max-train-clips` took a prefix of the word-sorted cache; it now takes a
    fixed-seed random subset.

## Dataset facts and sources (beside `results/data/data_manifest.json`)

Checked 2026-11-11 for the restart. "Read" means read directly in the source;
"summarized" means it reached this project through a fetch summarizer.

| Fact | Value | Source and quote | Confidence |
| --- | --- | --- | --- |
| License | CC BY 4.0 | Archive `README.md`: "It's licensed under the Creative Commons BY 4.0 license"; archive `LICENSE` is the "Attribution 4.0 International" text (read on klone) | high |
| Canonical URL | `http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz` (used by `scripts/download_data.py`) | Archive `README.md`: "Its original location was at http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz" (read); same URL as a link annotation in the paper PDF (summarized) | high |
| Mirror URL | `https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz` | TensorFlow `speech_commands/train.py`, `--data_url` default (read with curl) | high |
| Clip count | 105,829 | Archive `README.md`: "version 0.02 of the data set containing 105,829 audio files"; 105,835 wav files on disk = 105,829 + 6 noise files (counted) | high |
| Twelve classes | ten words plus silence and unknown | `train.py`: `default='yes,no,up,down,left,right,on,off,stop,go'` for `--wanted_words` (read); `input_data.py`: "return [SILENCE_LABEL, UNKNOWN_WORD_LABEL] + wanted_words" (summarized) | high / medium |
| Split definition | `validation_list.txt` and `testing_list.txt`; everything else is train | Archive `README.md`: "included in this archive as validation_list.txt and testing_list.txt", "Any files that aren't in either of these lists can be considered to be part of the training set" (read) | high |
| Augmentation recipe (TensorFlow example) | shift 100 ms, noise on 80 percent of clips at volume up to 0.1, silence 10 percent, unknown 10 percent | `train.py` argument definitions, read with curl: `--time_shift_ms` `default=100.0`, `--background_frequency` `default=0.8`, `--background_volume` `default=0.1`, `--silence_percentage` `default=10.0`, `--unknown_percentage` `default=10.0`; shift draw "time_shift_amount = np.random.randint(-time_shift, time_shift)" in `input_data.py` (summarized, and quoted earlier by Worker D) | high |

Deviation from the example recipe, kept from D1.3: noise is mixed at an SNR
uniform in [0, 20] dB rather than a volume, so the level is interpretable.

Not confirmed: the paper PDF (arXiv 1804.03209) could not be read as text by
the worker, so no fact above rests on the paper. The TFDS catalog shows CC BY
4.0 for the article, and notes that its separate test archive uses regular
one-second silence files; this project renders silence from training noise in
every split and uses the in-archive `testing_list.txt`, whose test split here
has 4,890 items.

Worker G (Haiku, two passes, 9 tool calls in total) returned 16 then 11
records, all summarized and medium confidence. It did not fetch the PDF on the
first pass, and its first-pass augmentation quotes were help strings without
the numeric defaults; it was sent back once. Action: the license, URL, split,
and train.py defaults above were re-checked directly by the orchestrator, and
those rows cite the direct reads.

Split sizes (seed 0, `results/data/splits_summary.json`): train 36,923,
validation 4,445, test 4,890. Training noise: doing_the_dishes, dude_miaowing,
pink_noise, white_noise. Held-out noise: exercise_bike, running_tap.

## Silence leakage and the robustness review (2026-11-11, about 21:25)

- Worker H (Haiku, code review of the mixing and noise handling; 7 tool calls,
  all sources loaded). SNR: both `mix_noise` and `mix_at_snr` compute the gain
  from an RMS ratio, so the SNR is a power ratio; the worker measured realized
  SNR equal to the target on unclipped mixes. The final clip to [-1, 1] lowers
  the noise actually added on loud clips (a 0.9-amplitude sine at 0 dB came out
  at about 2 dB). Held-out noise: never reaches training, validation, or the
  silence renderings, and no training noise enters the robustness noise.
- Leak found by the worker and confirmed by the orchestrator on the full
  splits: silence items in every split are rendered from the four training
  noise recordings at offsets drawn independently per split. All 408 test and
  all 371 validation silence items overlap a training silence segment from the
  same file, with a median overlap of 97 percent of the clip (each recording is
  about a minute long and carries about 760 training segments). Test-set
  silence accuracy, clean or noisy, therefore measures near-duplicates of
  training audio. Keyword and unknown clips are unaffected. Fix (not yet
  applied): split each training noise recording into disjoint time ranges per
  split, re-render the silence rows of the three waveform caches, retrain.
- Applied: `Trainer.setup_data` refuses a training noise list that contains a
  held-out file; `scripts/robustness.py` records clipped-clip counts and the
  realized SNR per level, and its docstring states the silence base audio.
- Provenance note: run records read the commit marker that `sync.sh` leaves on
  the mirror when the record is written, so a sync during a run stamps that run
  with the later marker.

## Ablation from tcn_w48 (2026-11-11, results/ablation.csv, figures/ablation.pdf)

- Base chosen from the sweep: tcn_w48, test accuracy 0.931 / 0.936 / 0.940
  (min / median / max, 3 seeds), every seed above every tcn_w32 seed.
- Nine runs, all forced to fp32 so CPU and GPU workers compute the same
  arithmetic; base rerun in the same group so deltas are paired by seed. The
  CPU base seed 2 reproduced its sweep accuracy exactly (0.9403).
- 0.5 s input: -9.5 points mean (per seed -9.06, -9.43, -10.02); unknown
  accuracy falls from about 0.84 to about 0.68. Matters.
- No augmentation: +1.3 points on the clean test set (per seed +1.57, +1.53,
  +0.86). Augmentation exists for noise robustness, which this clean test does
  not measure; every base run's best epoch was the last (12), so the
  augmented runs had not converged at 12 epochs.
- Bootstrap intervals over three paired deltas are the range of those deltas;
  they are wide and coarse by construction.
- Silence accuracy is 1.000 in base and no-augmentation runs; see the silence
  leakage note.

## Silence leak closed for evaluation (2026-11-11, about 21:37 to 21:52)

- `scripts/fix_silence.py` re-rendered the 371 validation and 408 test silence
  items from the two held-out recordings (validation from the first half of
  each, test from the second half), keeping item counts, order, labels, gains,
  and one-second lengths. Non-silence rows are byte-identical (checked).
  Corrected caches: `$KWS_CACHE_DIR/logmel40_silence_heldout`; summary:
  `results/data/silence_heldout.json`. Nothing was retrained; training data,
  original caches, split file, and run records are unchanged.
- All 24 checkpoints were re-scored on both caches as eval items on the CPU
  workers (`scripts/quantize.py --eval-only`), in about 8 minutes:
  `results/eval_corrected.csv`. Checks: every original re-score matches its run
  record; 11-class accuracy (silence excluded) is identical on both caches.
- Corrected test accuracy falls by 0.1 to 1.2 points for the sweep and
  baseline configurations, and by 4.5 to 5.2 points for the 0.5 s ablation,
  whose corrected silence accuracy is 0.42.
- Model selection used the leaked sets. Checkpoints were selected by the best
  epoch on the leaked validation set, and the base configuration (tcn_w48) was
  chosen by median test accuracy, which is selection on the test set. Checked
  afterwards on the corrected validation set: tcn_w48 still ranks first
  (median 0.936; worst seed 0.935 above the best tcn_w32 seed, 0.929).
- Quantization on the corrected sets: tcn_w48, three seeds, PTQ and a 3-epoch
  QAT fine-tune (`runs/sweep/tcn_w48_s*/quant_corrected/`). Robustness with
  held-out noise on the corrected test set: `results/robustness_corrected.csv`,
  `figures/robustness_corrected.pdf`. Caveat: the corrected silence clips and
  the added robustness noise come from the same two held-out recordings.
- Regenerated figures carry `corrected` in the file name:
  `figures/sweep_corrected.pdf`, `figures/ablation_corrected.pdf`,
  `figures/robustness_corrected.pdf`. The original figures remain.

## History rewrite (2026-11-11, before any push of these commits)

The nine commits after 1c8cc9b were rewritten to remove the account name from
file paths in four generated files (`results/data/disk_usage.txt`,
`results/demo_replay_log.txt`, and two `quant_record.json` files); every other
change, every commit message, and the final tree (8c30753) are identical. Run,
quantization, and evaluation records written before the rewrite quote the old
hashes in `git_commit` and are left unchanged; this map resolves them:

| old | new | commit |
| --- | --- | --- |
| 916b88c | 96f2a5d | Phase 1 results |
| e3aad8d | 2e08859 | Worker: items wait for required files |
| 6666b6b | 5c7e9e0 | Int8 quantization |
| aeb90fe | 27b6700 | Sweep figure (quoted as aeb90fe...-dirty by 28 records) |
| ac86913 | ffd1a69 | CPU workers, end-time fix, reports |
| cc09d3b | 64ebdca | Ablation from tcn_w48 |
| adedb8e | 9049759 | Microphone demo |
| 1e98357 | b272dfb | Demo figure line wrap (quoted as 1e98357...-dirty by 3 records) |
| 105fc70 | cdc2a3d | Silence leak closed |

The pushed commit 95ae65f still contains the account name in `BRIEF.md`
(removed from the tree by 8270305); removing it would require rewriting
published history and a force push, which has not been done. Git author and
committer fields carry the account owner's address (decision D0.4).

## Study closed (2026-11-11, about 22:15)

- Report: `report/README.md`; audit: `report/AUDIT.md` (323 numbers, 11
  citation fixes, no value errors; 9 figures, 8 relabeled or re-laid-out).
- Workers stopped with `queue/STOP`; no jobs remain. Compute: 0.61 GPU-hours,
  94.1 CPU core-hours (`results/compute_usage.txt`). Disk: 27 GB on scrubbed,
  over the 20 GB budget (`results/disk_usage_final.txt`).
- Skipped or not done: the per-seed baseline validation-curve figure; PTQ on
  a second candidate configuration; the onnxruntime latency benchmark (50
  warmup, 200 timed); the median confusion matrix of the best QAT model;
  robustness of the no-augmentation model; any on-device measurement.
- Resolved after close-out: `BRIEF.md` dropped from the whole history and the
  CLAUDE.md references rule narrowed (see the third history rewrite below).

## Second history rewrite (2026-11-11, before the push)

The earlier `figures/demo.png` showed the account name as rendered text, which
a text search cannot find. Its blob was replaced by the re-rendered image in
every unpushed commit that held it; nothing else changed, and the final tree is
identical (a2a6e44). The map above now gives the final hashes: 1645495 became
9049759, 082e925 became b272dfb, 189412b became cdc2a3d, 4cc1e43 became
d607c71, and a44ac10 became c1c97c9. Commits before the microphone demo kept
their hashes.

## Third history rewrite (2026-11-11, whole history)

`BRIEF.md` was dropped from every commit (it held the account name; it had
already been deleted from the tree, so the head tree is unchanged, 62930b9),
and file contents and messages were scrubbed for the account name, which
matched nothing else. Every message, author, and date is unchanged; the only
content difference is `BRIEF.md` in the first commit. A backup bundle of the
pre-rewrite history was kept outside the repository until the push was
verified. Every commit hash changed; this table maps every hash quoted
anywhere in this repository (this file, `report/AUDIT.md`, and the
`git_commit` fields of run records) to its final hash:

| final | earlier hashes, oldest first | commit |
| --- | --- | --- |
| ac140fb | 95ae65f | Phase 0: prompting protocol, scaffold, and cluster access |
| d726f44 | 8270305 | Remove the one-shot brief; the project continues phase by phase |
| 02e1736 | ee277eb | Standing rules: three-seed minimum and a three-hour time box with a wo |
| 77bbc1d | 050cb2c | Provenance: commit marker for the cluster mirror and remote environmen |
| 7e0db4c | a9e222a | Phase 1: dataset splits, log-mel and MFCC front end, augmentation, cac |
| fdff75f | ed5d785 | Phase 2: model families, budget accounting, and the resumable training |
| ae2a19d | 400d244 | Work queue: long-lived GPU workers on ckpt-all and a CUDA probe item |
| c45181d | 1c8cc9b | Notes: worker-queue decision and the restart code review |
| e25cfb8 | 916b88c, 96f2a5d | Phase 1 results: manifests, split summary, cache metadata, data figure |
| 3b3b46d | e3aad8d, 2e08859 | Worker: items wait for required files; quant item kind |
| 10fa63d | 6666b6b, 5c7e9e0 | Int8 quantization: PTQ, QAT, ONNX export, flash and liveness RAM accou |
| 5a4bf82 | aeb90fe, 27b6700 | Sweep figure: accuracy against parameters and MACs with the Pareto fro |
| 1d435b0 | ac86913, ffd1a69 | CPU workers, worker end-time fix, robustness and quantization reports, |
| a4a2847 | cc09d3b, 64ebdca | Ablation from tcn_w48: 0.5 s input and no augmentation, three paired s |
| 2c60123 | adedb8e, 1645495, 9049759 | Microphone demo: ring buffer, training front end, int8 ONNX every 100  |
| 84cfde0 | 1e98357, 082e925, b272dfb | Wrap a long line in the demo figure script |
| c0367d7 | 105fc70, 189412b, cdc2a3d | Close the silence leak for evaluation; re-score all checkpoints; live  |
| acfd60e | 4cc1e43, d607c71 | Notes: hash map for the history rewrite |
| 655afe5 | a44ac10, c1c97c9 | Report, audit, and close-out |
| 7abf280 | 6b7af7c | Notes: final hash map after replacing the old demo image in history |
| 05ec976 | 49f4572 | CLAUDE.md: the stand-alone rule allows the required dataset citation |
