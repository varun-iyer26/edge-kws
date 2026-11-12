"""Training loop with per-epoch checkpoints and exact resume.

One run directory holds ``config.json``, ``log.csv`` (one row per epoch),
``ckpt.pt`` (the resumable state), and ``record.json`` (written once, when the
run is complete). Starting a run whose record exists is a no-op; starting one
whose checkpoint exists continues from the next epoch. A job array on a
preemptible partition therefore loses at most one epoch per preemption.

Data flow per step: int16 waveforms from the training cache are moved to the
device, augmented (time shift, then background noise at a random SNR), passed
through the float32 front end, and standardized inside the model. Validation
and test features are computed from the clean waveforms by the same front end.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from kws.augment import AugmentConfig, NoisePool, augment_batch
from kws.budget import measure
from kws.data import CLASSES, HELDOUT_NOISE, load_noise_files
from kws.features import FeatureConfig, FrontEnd, pcm16_to_float
from kws.models import ModelConfig, build_model
from kws.records import gpu_info, write_record
from kws.utils import config_hash, git_commit, host_context, seed_everything, slurm_context

LOG_FIELDS = [
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "lr",
    "epoch_time_s",
    "wall_time_s",
    "timestamp",
]


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def native_bf16(device: torch.device) -> bool:
    """True when the GPU has bfloat16 tensor-core support (compute capability 8.0 or later).

    ``torch.cuda.is_bf16_supported()`` also returns True on older GPUs where
    bfloat16 is only emulated, which is slow; those must take the fp16 path.
    """
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


def pick_precision(requested: str, device: torch.device) -> str:
    """``auto`` gives bf16 on native-bf16 GPUs, otherwise fp16 with dynamic loss scaling."""
    if device.type != "cuda":
        return "fp32"
    if requested == "auto":
        return "bf16" if native_bf16(device) else "fp16"
    if requested == "bf16" and not native_bf16(device):
        name = torch.cuda.get_device_name(device)
        raise ValueError(f"bf16 requested but {name} lacks native bf16")
    return requested


def subset_indices(n_total: int, n: int | None, seed: int = 0) -> np.ndarray:
    """Sorted indices of a seeded random subset of size ``n`` (all when n is None or >= n_total).

    The caches are stored in split-definition order, which groups clips by word,
    so a prefix of the cache would cover only one or two classes.
    """
    if n is None or n >= n_total:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=n, replace=False))


def lr_at(step: int, total_steps: int, warmup_steps: int, peak: float) -> float:
    """Linear warmup to ``peak`` then cosine annealing to zero."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Decoupled weight decay on weight matrices only, not on biases or BatchNorm."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class Trainer:
    def __init__(
        self,
        config: dict,
        seed: int,
        run_dir: str | Path,
        cache_dir: str | Path,
        data_root: str | Path,
        train_noise: list[str],
        group: str = "default",
        device: str | None = None,
        max_train_clips: int | None = None,
    ):
        self.config = config
        self.seed = seed
        self.group = group
        self.run_dir = Path(run_dir)
        self.cache_dir = Path(cache_dir)
        self.data_root = Path(data_root)
        self.train_noise = train_noise
        self.max_train_clips = max_train_clips
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.feature_cfg = FeatureConfig.from_dict(config["feature"])
        self.augment_cfg = AugmentConfig(**config["augment"])
        self.tc = config["train"]
        self.precision = pick_precision(self.tc["precision"], self.device)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    def setup_data(self) -> None:
        wav = np.load(self.cache_dir / "wav_train.npy", mmap_mode="r")
        labels = np.load(self.cache_dir / "labels_train.npy")
        if self.max_train_clips is not None:
            keep = subset_indices(len(labels), self.max_train_clips)
            wav, labels = wav[keep], labels[keep]
        self.train_wav = torch.from_numpy(np.array(wav, dtype=np.int16, copy=True))
        self.train_labels = torch.from_numpy(np.array(labels))
        self.eval_sets = {}
        for split in ("validation", "test"):
            w = np.load(self.cache_dir / f"wav_{split}.npy", mmap_mode="r")
            y = np.load(self.cache_dir / f"labels_{split}.npy")
            w = np.array(w, dtype=np.int16, copy=True)
            self.eval_sets[split] = (torch.from_numpy(w), torch.from_numpy(y))
        self.front = FrontEnd(self.feature_cfg).to(self.device)
        self.noise_pool = None
        if self.augment_cfg.enabled and self.augment_cfg.noise_prob > 0:
            leaked = set(self.train_noise) & set(HELDOUT_NOISE)
            if leaked:
                raise ValueError(f"held-out noise {sorted(leaked)} in the training noise list")
            files = load_noise_files(self.data_root, self.train_noise)
            files = {k: torch.from_numpy(v) for k, v in files.items()}
            self.noise_pool = NoisePool(files, self.feature_cfg.clip_samples, self.device)

    @torch.no_grad()
    def feature_stats(self) -> dict:
        """Scalar mean and std of clean training features over the training split.

        ``stats_clips`` null (the default) uses every training clip, which for the
        cached log-mel front end matches ``train_mean``/``train_std`` in the cache's
        ``meta.json``. The statistics are recomputed here rather than read from the
        cache because sweep and ablation configs may use a different front end.
        An integer ``stats_clips`` takes a fixed-seed random subset (for tests),
        never a prefix: the cache groups clips by word.
        """
        cap = self.tc.get("stats_clips")
        idx = torch.from_numpy(
            subset_indices(self.train_wav.shape[0], None if cap is None else int(cap))
        )
        n = int(idx.numel())
        total, total_sq, count = 0.0, 0.0, 0
        for start in range(0, n, 1024):
            x = pcm16_to_float(self.train_wav[idx[start : start + 1024]]).to(self.device)
            f = self.front(x).double()
            total += float(f.sum())
            total_sq += float(f.square().sum())
            count += f.numel()
        mean = total / count
        std = math.sqrt(max(total_sq / count - mean * mean, 1e-12))
        return {"mean": mean, "std": std, "clips_used": n}

    # ----------------------------------------------------------------- model
    def setup_model(self, stats: dict) -> None:
        mc = dict(self.config["model"])
        mc["feature_mean"] = stats["mean"]
        mc["feature_std"] = stats["std"]
        self.model_cfg = ModelConfig.from_dict(mc)
        self.model = build_model(self.model_cfg).to(self.device)
        example = torch.zeros(1, *self.feature_cfg.shape, device=self.device)
        self.budget = measure(self.model, example)
        self.optimizer = torch.optim.AdamW(
            param_groups(self.model, self.tc["weight_decay"]), lr=self.tc["lr"], betas=(0.9, 0.999)
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.precision == "fp16"))
        self.criterion = nn.CrossEntropyLoss(label_smoothing=self.tc["label_smoothing"])
        self.steps_per_epoch = math.ceil(self.train_wav.shape[0] / self.tc["batch_size"])
        self.total_steps = self.steps_per_epoch * self.tc["epochs"]
        self.warmup_steps = int(round(self.tc["warmup_epochs"] * self.steps_per_epoch))

    # ------------------------------------------------------------ checkpoints
    @property
    def ckpt_path(self) -> Path:
        return self.run_dir / "ckpt.pt"

    @property
    def record_path(self) -> Path:
        return self.run_dir / "record.json"

    def save_ckpt(self) -> None:
        state = {
            "epoch": self.epoch,
            "step": self.step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "best_state": self.best_state,
            "wall_time_s": self.wall_time_s,
            "sessions": self.sessions,
            "last_train_loss": self.last_train_loss,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
        }
        tmp = self.ckpt_path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.ckpt_path)

    def load_ckpt(self) -> bool:
        if not self.ckpt_path.exists():
            return False
        state = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.epoch = state["epoch"]
        self.step = state["step"]
        self.best_val_acc = state["best_val_acc"]
        self.best_epoch = state["best_epoch"]
        self.best_state = state["best_state"]
        self.wall_time_s = state["wall_time_s"]
        self.sessions = state["sessions"]
        self.last_train_loss = state["last_train_loss"]
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        return True

    # -------------------------------------------------------------- training
    def _autocast(self):
        if self.precision == "fp32":
            return torch.autocast("cpu", enabled=False)
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        return torch.autocast("cuda", dtype=dtype)

    def train_epoch(self) -> tuple[float, float]:
        self.model.train()
        epoch = self.epoch + 1
        # Independent streams per (seed, epoch, purpose); no two triples share a seed.
        order_seed, aug_seed = (
            int(np.random.SeedSequence([self.seed, epoch, stream]).generate_state(1)[0])
            for stream in (0, 1)
        )
        order_gen = torch.Generator().manual_seed(order_seed)
        perm = torch.randperm(self.train_wav.shape[0], generator=order_gen)
        aug_gen = torch.Generator(device=self.device).manual_seed(aug_seed)
        bs = self.tc["batch_size"]
        loss_sum, correct, seen = 0.0, 0, 0
        for b in range(self.steps_per_epoch):
            idx = perm[b * bs : (b + 1) * bs]
            wav = pcm16_to_float(self.train_wav[idx]).to(self.device, non_blocking=True)
            y = self.train_labels[idx].to(self.device, non_blocking=True)
            with torch.no_grad():
                wav = augment_batch(
                    wav, self.augment_cfg, self.noise_pool, aug_gen, self.feature_cfg.sample_rate
                )
                feats = self.front(wav)
            lr = lr_at(self.step, self.total_steps, self.warmup_steps, self.tc["lr"])
            for g in self.optimizer.param_groups:
                g["lr"] = lr
            with self._autocast():
                logits = self.model(feats)
                loss = self.criterion(logits.float(), y)
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.tc["grad_clip"])
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.step += 1
            loss_sum += float(loss.detach()) * y.shape[0]
            correct += int((logits.argmax(1) == y).sum())
            seen += y.shape[0]
        return loss_sum / seen, correct / seen

    @torch.no_grad()
    def evaluate(self, split: str, model: nn.Module | None = None) -> dict:
        model = model or self.model
        model.eval()
        wav_all, y_all = self.eval_sets[split]
        bs = self.tc["eval_batch_size"]
        n_cls = len(CLASSES)
        confusion = torch.zeros(n_cls, n_cls, dtype=torch.long)
        loss_sum = 0.0
        ce = nn.CrossEntropyLoss(reduction="sum")
        for start in range(0, wav_all.shape[0], bs):
            wav = pcm16_to_float(wav_all[start : start + bs]).to(self.device)
            y = y_all[start : start + bs].to(self.device)
            logits = model(self.front(wav)).float()
            loss_sum += float(ce(logits, y))
            pred = logits.argmax(1)
            counts = torch.bincount(y * n_cls + pred, minlength=n_cls * n_cls)
            confusion += counts.view(n_cls, n_cls).cpu()
        n = int(confusion.sum())
        correct = int(confusion.diag().sum())
        per_class = {}
        for i, c in enumerate(CLASSES):
            row = int(confusion[i].sum())
            per_class[c] = float(confusion[i, i]) / row if row else 0.0
        return {
            "acc": correct / n,
            "loss": loss_sum / n,
            "n": n,
            "per_class_acc": per_class,
            "confusion": confusion.tolist(),
        }

    # ------------------------------------------------------------------- run
    def run(self) -> dict | None:
        if self.record_path.exists():
            print(f"record exists at {self.record_path}; nothing to do")
            return json.loads(self.record_path.read_text())
        seed_everything(self.seed)
        session_start = time.time()
        self.setup_data()
        stats = self.feature_stats()
        self.setup_model(stats)
        self.epoch, self.step = 0, 0
        self.best_val_acc, self.best_epoch, self.best_state = -1.0, 0, None
        self.wall_time_s, self.sessions, self.last_train_loss = 0.0, 0, float("nan")
        created_at = _now()
        resumed = self.load_ckpt()
        self.sessions += 1
        (self.run_dir / "config.json").write_text(json.dumps(self.config, indent=1) + "\n")
        log_path = self.run_dir / "log.csv"
        created_path = self.run_dir / "created_at.json"
        if resumed and created_path.exists():
            created_at = json.loads(created_path.read_text())["created_at"]
        else:
            created_path.write_text(json.dumps({"created_at": created_at}))
        # Keep only log rows the checkpoint covers: a preemption after a row was
        # appended but before the checkpoint was saved would otherwise leave a
        # duplicate row once that epoch is trained again.
        rows = []
        if resumed and log_path.exists():
            with open(log_path, newline="") as f:
                rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= self.epoch]
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, LOG_FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(
            f"{self.config['name']} seed {self.seed} on {self.device} ({self.precision}); "
            f"{self.budget.macs:,} MACs, {self.budget.params_trainable:,} params; "
            f"resume={resumed} from epoch {self.epoch}; session {self.sessions}",
            flush=True,
        )
        while self.epoch < self.tc["epochs"]:
            t0 = time.time()
            train_loss, train_acc = self.train_epoch()
            val = self.evaluate("validation")
            self.epoch += 1
            self.last_train_loss = train_loss
            if val["acc"] > self.best_val_acc:
                self.best_val_acc = val["acc"]
                self.best_epoch = self.epoch
                self.best_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
            epoch_time = time.time() - t0
            self.wall_time_s += epoch_time
            row = {
                "epoch": self.epoch,
                "train_loss": f"{train_loss:.5f}",
                "train_acc": f"{train_acc:.5f}",
                "val_loss": f"{val['loss']:.5f}",
                "val_acc": f"{val['acc']:.5f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.6e}",
                "epoch_time_s": f"{epoch_time:.2f}",
                "wall_time_s": f"{self.wall_time_s:.2f}",
                "timestamp": _now(),
            }
            with open(log_path, "a", newline="") as f:
                csv.DictWriter(f, LOG_FIELDS).writerow(row)
            print(
                f"epoch {self.epoch}/{self.tc['epochs']} loss {train_loss:.4f} "
                f"train_acc {train_acc:.4f} val_acc {val['acc']:.4f} ({epoch_time:.1f}s)",
                flush=True,
            )
            self.save_ckpt()

        best_model = build_model(self.model_cfg).to(self.device)
        best_model.load_state_dict(self.best_state)
        test = self.evaluate("test", best_model)
        torch.save(
            {"model_config": self.model_cfg.to_dict(), "state_dict": self.best_state},
            self.run_dir / "best.pt",
        )
        record = {
            "name": self.config["name"],
            "group": self.group,
            "seed": self.seed,
            "status": "complete",
            "config": self.config,
            "config_hash": config_hash({"config": self.config, "seed": self.seed}),
            "git_commit": git_commit(Path(__file__).resolve().parents[2]),
            "created_at": created_at,
            "finished_at": _now(),
            "host": host_context(),
            "slurm": slurm_context(),
            "gpu": gpu_info(),
            "precision_used": self.precision,
            "budget": {k: v for k, v in self.budget.to_dict().items() if k != "layers"},
            "feature_stats": stats,
            "train": {
                "epochs_target": self.tc["epochs"],
                "epochs_completed": self.epoch,
                "steps": self.step,
                "best_val_acc": self.best_val_acc,
                "best_epoch": self.best_epoch,
                "final_train_loss": self.last_train_loss,
                "wall_time_s": self.wall_time_s,
                "sessions": self.sessions,
                "train_clips": int(self.train_wav.shape[0]),
                "validation_clips": int(self.eval_sets["validation"][1].shape[0]),
                "session_wall_time_s": time.time() - session_start,
            },
            "test": test,
        }
        write_record(record, self.record_path)
        print(
            f"test acc {test['acc']:.4f} "
            f"(best val {self.best_val_acc:.4f} at epoch {self.best_epoch})"
        )
        return record


def main_from_args(args) -> dict | None:
    """Entry point shared by scripts/train.py and the tests."""
    from kws.configs import get_config

    if args.config_json:
        config = json.loads(Path(args.config_json).read_text())
    else:
        config = get_config(args.config)
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    summary = json.loads(Path(args.splits_summary).read_text())
    run_dir = Path(args.runs_dir) / args.group / f"{config['name']}_s{args.seed}"
    trainer = Trainer(
        config,
        args.seed,
        run_dir,
        args.cache,
        args.data_root,
        summary["train_noise"],
        group=args.group,
        device=args.device,
        max_train_clips=args.max_train_clips,
    )
    return trainer.run()
