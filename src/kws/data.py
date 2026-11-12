"""Speech Commands v2: scanning, the twelve-class splits, silence rendering, and caches.

Protocol. The ten target words are the classes 0 to 9. "unknown" (class 10)
is drawn from the other words of the same split, and "silence" (class 11) is
background noise at a random gain. In every split the number of unknown and of
silence examples is 10 percent of the number of keyword clips, rounded up,
which is the TensorFlow example's default and makes each of the twelve
classes about one twelfth of the set.

Noise files. Two of the six background recordings are held out for the
robustness evaluation only; the other four supply the silence class and the
training-time noise augmentation. The held-out files never touch training,
validation, or the clean test set.

Caches. Waveforms are stored as a memory-mapped int16 array of shape
(clips, 16000) per split; features as memory-mapped float16 arrays of shape
(clips, frames, bins). Both are written once by ``scripts/cache_features.py``
and read by every later stage.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from kws.features import SAMPLE_RATE

TARGET_WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
UNKNOWN = "unknown"
SILENCE = "silence"
CLASSES = [*TARGET_WORDS, UNKNOWN, SILENCE]
LABEL_INDEX = {c: i for i, c in enumerate(CLASSES)}
NOISE_DIR = "_background_noise_"
HELDOUT_NOISE = ("exercise_bike.wav", "running_tap.wav")
SPLITS = ("train", "validation", "test")
CLIP_SAMPLES = SAMPLE_RATE
UNKNOWN_FRACTION = 0.10
SILENCE_FRACTION = 0.10


@dataclass(frozen=True)
class ClipRef:
    """One wav file: path relative to the dataset root, its word, and its split."""

    path: str
    word: str
    split: str


def _read_list(path: Path) -> set[str]:
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def scan_dataset(root: str | Path) -> tuple[list[ClipRef], list[str]]:
    """List every word clip with its split, and the background-noise file names.

    Split membership comes from the dataset's own ``validation_list.txt`` and
    ``testing_list.txt``; every other clip is training data.
    """
    root = Path(root)
    validation = _read_list(root / "validation_list.txt")
    testing = _read_list(root / "testing_list.txt")
    overlap = validation & testing
    if overlap:
        raise ValueError(f"{len(overlap)} clips appear in both list files")
    clips: list[ClipRef] = []
    for word_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        word = word_dir.name
        if word.startswith(("_", ".")):  # _background_noise_, hidden directories
            continue
        for wav in sorted(word_dir.glob("*.wav")):
            rel = f"{word}/{wav.name}"
            if rel in validation:
                split = "validation"
            elif rel in testing:
                split = "test"
            else:
                split = "train"
            clips.append(ClipRef(rel, word, split))
    noise_files = sorted(p.name for p in (root / NOISE_DIR).glob("*.wav"))
    return clips, noise_files


def load_wav_int16(path: str | Path, n_samples: int = CLIP_SAMPLES) -> np.ndarray:
    """Read a 16 kHz mono 16-bit wav and fix its length by zero-padding or truncating the end."""
    data, sr = sf.read(path, dtype="int16", always_2d=False)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: sample rate {sr}, expected {SAMPLE_RATE}")
    if data.ndim != 1:
        raise ValueError(f"{path}: expected mono, got shape {data.shape}")
    if n_samples is None:
        return data
    if len(data) >= n_samples:
        return data[:n_samples]
    out = np.zeros(n_samples, dtype=np.int16)
    out[: len(data)] = data
    return out


def load_noise_files(root: str | Path, names: list[str] | tuple[str, ...]) -> dict[str, np.ndarray]:
    """Full-length background recordings as float32 in [-1, 1), keyed by file name."""
    root = Path(root)
    out = {}
    for name in names:
        wav = load_wav_int16(root / NOISE_DIR / name, n_samples=None)
        out[name] = wav.astype(np.float32) / 32768.0
    return out


def render_silence(
    noise: np.ndarray, offset: int, gain: float, n_samples: int = CLIP_SAMPLES
) -> np.ndarray:
    """A silence example: ``gain`` times one second of a background recording, as int16."""
    seg = noise[offset : offset + n_samples].astype(np.float32) * np.float32(gain)
    return np.clip(np.round(seg * 32768.0), -32768, 32767).astype(np.int16)


def build_splits(
    root: str | Path,
    seed: int = 0,
    unknown_fraction: float = UNKNOWN_FRACTION,
    silence_fraction: float = SILENCE_FRACTION,
    heldout_noise: tuple[str, ...] = HELDOUT_NOISE,
) -> dict:
    """The twelve-class split definition as a JSON-serializable dictionary.

    Each split lists items ``{"path", "word", "label"}`` for word clips and
    ``{"silence": {"noise", "offset", "gain"}, "label"}`` for rendered
    silence. Unknown clips are sampled without replacement from the split's
    non-target words with a NumPy generator seeded from ``seed`` and the split
    index, so the definition is reproducible from this function alone.
    """
    root = Path(root)
    clips, noise_files = scan_dataset(root)
    missing = [n for n in heldout_noise if n not in noise_files]
    if missing:
        raise ValueError(f"held-out noise files not present: {missing}")
    train_noise = [n for n in noise_files if n not in heldout_noise]
    noise_lengths = {}
    for name in train_noise:
        info = sf.info(root / NOISE_DIR / name)
        noise_lengths[name] = int(info.frames)

    splits: dict[str, list[dict]] = {}
    counts: dict[str, dict[str, int]] = {}
    word_counts: dict[str, dict[str, int]] = {}
    for si, split in enumerate(SPLITS):
        rng = np.random.default_rng([seed, si])
        in_split = [c for c in clips if c.split == split]
        keywords = [c for c in in_split if c.word in TARGET_WORDS]
        pool = [c for c in in_split if c.word not in TARGET_WORDS]
        n_unknown = math.ceil(len(keywords) * unknown_fraction)
        n_silence = math.ceil(len(keywords) * silence_fraction)
        if n_unknown > len(pool):
            raise ValueError(f"{split}: {n_unknown} unknown requested, {len(pool)} available")
        chosen = rng.choice(len(pool), size=n_unknown, replace=False)
        unknown = [pool[i] for i in sorted(chosen.tolist())]
        items = [{"path": c.path, "word": c.word, "label": LABEL_INDEX[c.word]} for c in keywords]
        items += [{"path": c.path, "word": c.word, "label": LABEL_INDEX[UNKNOWN]} for c in unknown]
        for _ in range(n_silence):
            name = train_noise[int(rng.integers(len(train_noise)))]
            offset = int(rng.integers(0, noise_lengths[name] - CLIP_SAMPLES + 1))
            gain = float(rng.uniform(0.0, 1.0))
            items.append(
                {
                    "silence": {"noise": name, "offset": offset, "gain": round(gain, 6)},
                    "label": LABEL_INDEX[SILENCE],
                }
            )
        splits[split] = items
        per_class = {c: 0 for c in CLASSES}
        for it in items:
            per_class[CLASSES[it["label"]]] += 1
        counts[split] = per_class
        wc: dict[str, int] = {}
        for c in in_split:
            wc[c.word] = wc.get(c.word, 0) + 1
        word_counts[split] = dict(sorted(wc.items()))

    return {
        "seed": seed,
        "classes": CLASSES,
        "unknown_fraction": unknown_fraction,
        "silence_fraction": silence_fraction,
        "noise_files": noise_files,
        "train_noise": train_noise,
        "heldout_noise": list(heldout_noise),
        "counts": counts,
        "word_counts": word_counts,
        "splits": splits,
    }


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=False)
        f.write("\n")


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_paths(split_items: list[dict]) -> set[str]:
    return {it["path"] for it in split_items if "path" in it}


def check_split_integrity(splits: dict) -> None:
    """Raise if any clip path appears in two splits or any label is out of range."""
    seen: dict[str, str] = {}
    for name, items in splits["splits"].items():
        for it in items:
            if not 0 <= it["label"] < len(CLASSES):
                raise ValueError(f"{name}: label {it['label']} out of range")
            if "path" in it:
                if it["path"] in seen:
                    raise ValueError(f"{it['path']} in both {seen[it['path']]} and {name}")
                seen[it["path"]] = name


def render_split_waveforms(
    root: str | Path, splits: dict, split: str, out_path: str | Path
) -> np.memmap:
    """Write the int16 waveform cache for one split and return it opened read-only."""
    root = Path(root)
    items = splits["splits"][split]
    noises = load_noise_files(root, splits["train_noise"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.int16, shape=(len(items), CLIP_SAMPLES)
    )
    for i, it in enumerate(items):
        if "path" in it:
            mm[i] = load_wav_int16(root / it["path"])
        else:
            s = it["silence"]
            mm[i] = render_silence(noises[s["noise"]], s["offset"], s["gain"])
    mm.flush()
    del mm
    return np.load(out_path, mmap_mode="r")


def split_labels(splits: dict, split: str) -> np.ndarray:
    return np.array([it["label"] for it in splits["splits"][split]], dtype=np.int64)


def clip_ref_dicts(clips: list[ClipRef]) -> list[dict]:
    return [asdict(c) for c in clips]
