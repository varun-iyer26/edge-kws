# Working notes

Read after any context reset, together with `CLAUDE.md`. Newest decisions are
appended at the end of each section; nothing is deleted, only marked superseded.

## Current phase

Phase 0 (prompting protocol, scaffold, access) in progress.

## Status by phase

| Phase | State | Check |
| --- | --- | --- |
| 0 Protocol, scaffold, access | in progress | pending |
| 1 Data and features | not started | |
| 2 Baseline | not started | |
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

