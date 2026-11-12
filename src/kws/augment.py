"""Waveform-domain training augmentation on the device.

Time shift and background-noise mixing act on float waveforms in [-1, 1]
before the front end, so the features a model trains on come from the same
arithmetic as the clean features it is evaluated on. All randomness comes from
one ``torch.Generator`` on the device, which the trainer re-seeds from
(seed, epoch) at the start of every epoch, so an epoch is reproducible whether
or not the run was interrupted and resumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class AugmentConfig:
    enabled: bool = True
    time_shift_ms: float = 100.0
    noise_prob: float = 0.8
    snr_db_min: float = 0.0
    snr_db_max: float = 20.0
    min_speech_rms: float = 1e-4  # below this the clip's SNR is undefined; skip mixing


class NoisePool:
    """Training background recordings concatenated on the device, with per-file ranges."""

    def __init__(self, files: dict[str, Tensor], clip_samples: int, device):
        names = sorted(files)
        self.names = names
        starts, lengths = [], []
        pos = 0
        pieces = []
        for n in names:
            x = files[n].to(torch.float32).flatten()
            if x.numel() < clip_samples:
                raise ValueError(f"noise file {n} shorter than one clip")
            pieces.append(x)
            starts.append(pos)
            lengths.append(x.numel())
            pos += x.numel()
        self.pool = torch.cat(pieces).to(device)
        self.starts = torch.tensor(starts, device=device)
        self.max_offsets = torch.tensor([ln - clip_samples for ln in lengths], device=device)
        self.clip_samples = clip_samples
        self.device = device

    def segments(self, n: int, gen: torch.Generator) -> Tensor:
        """``n`` random one-clip segments, file chosen uniformly, offset uniform within it."""
        file_idx = torch.randint(len(self.names), (n,), generator=gen, device=self.device)
        u = torch.rand(n, generator=gen, device=self.device)
        offsets = (u * (self.max_offsets[file_idx] + 1).to(torch.float32)).long()
        offsets = torch.minimum(offsets, self.max_offsets[file_idx])
        base = self.starts[file_idx] + offsets
        idx = base[:, None] + torch.arange(self.clip_samples, device=self.device)[None, :]
        return self.pool[idx]


def time_shift(wav: Tensor, max_shift: int, gen: torch.Generator) -> Tensor:
    """Shift each clip by an integer in [-max_shift, max_shift] samples, zero-filled."""
    b, n = wav.shape
    shift = torch.randint(-max_shift, max_shift + 1, (b,), generator=gen, device=wav.device)
    padded = torch.nn.functional.pad(wav, (max_shift, max_shift))
    # out[t] = wav[t - shift]; in padded coordinates that is index t - shift + max_shift.
    idx = (max_shift - shift)[:, None] + torch.arange(n, device=wav.device)[None, :]
    return padded.gather(1, idx)


def mix_noise(wav: Tensor, noise: Tensor, cfg: AugmentConfig, gen: torch.Generator) -> Tensor:
    """Add ``noise`` to a random subset of clips at a per-clip SNR uniform in the config range."""
    b = wav.shape[0]
    rms_s = wav.square().mean(dim=1).sqrt()
    rms_n = noise.square().mean(dim=1).sqrt()
    snr_db = cfg.snr_db_min + (cfg.snr_db_max - cfg.snr_db_min) * torch.rand(
        b, generator=gen, device=wav.device
    )
    gain = rms_s / (rms_n.clamp_min(1e-8) * torch.pow(10.0, snr_db / 20.0))
    apply = torch.rand(b, generator=gen, device=wav.device) < cfg.noise_prob
    apply &= rms_s >= cfg.min_speech_rms
    gain = torch.where(apply, gain, torch.zeros_like(gain))
    return (wav + gain[:, None] * noise).clamp_(-1.0, 1.0)


def augment_batch(
    wav: Tensor, cfg: AugmentConfig, pool: NoisePool | None, gen: torch.Generator, sample_rate: int
) -> Tensor:
    if not cfg.enabled:
        return wav
    max_shift = int(round(cfg.time_shift_ms * sample_rate / 1000.0))
    if max_shift > 0:
        wav = time_shift(wav, max_shift, gen)
    if pool is not None and cfg.noise_prob > 0:
        noise = pool.segments(wav.shape[0], gen)
        wav = mix_noise(wav, noise, cfg, gen)
    return wav


def mix_at_snr(
    wav: Tensor, noise: Tensor, snr_db: float, reference_rms: Tensor | None = None
) -> Tensor:
    """Deterministic mixing for evaluation: every clip gets noise at exactly ``snr_db``.

    The speech level is the clip's own RMS, or ``reference_rms`` (one value per
    clip) when given; the robustness evaluation passes the median keyword RMS
    for silence clips, whose own RMS does not define an SNR.
    """
    rms_s = wav.square().mean(dim=1).sqrt() if reference_rms is None else reference_rms
    rms_n = noise.square().mean(dim=1).sqrt().clamp_min(1e-8)
    gain = rms_s / (rms_n * 10.0 ** (snr_db / 20.0))
    return (wav + gain[:, None] * noise).clamp(-1.0, 1.0)
