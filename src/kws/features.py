"""Log-mel and MFCC front end.

One module serves training, evaluation, the ONNX export checks, and the
microphone demo, so the arithmetic a model sees is identical everywhere. The
front end is pure torch (``torch.stft`` plus a NumPy-built mel filterbank) and
runs on whichever device the waveform batch lives on.

Framing convention. A 1 s clip at 16 kHz with a 30 ms window and 10 ms hop
gives 98 frames: the signal is zero-padded by (n_fft - win_length) / 2 on each
side so that the first window starts at sample 0, and ``torch.stft`` is called
with ``center=False``, which yields 1 + (16000 + 32 - 512) // 160 = 98 frames.
A 0.5 s clip gives 48 frames by the same formula.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import Tensor, nn

SAMPLE_RATE = 16000


def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
    """HTK mel scale."""
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m: np.ndarray | float) -> np.ndarray | float:
    """Inverse of :func:`hz_to_mel`."""
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    n_fft: int, n_mels: int, sample_rate: int, fmin: float, fmax: float
) -> np.ndarray:
    """Triangular mel filters on the one-sided FFT grid, shape (n_mels, n_fft // 2 + 1).

    Filters are not area-normalized, following the HTK convention, so every
    filter peaks at 1.0 and adjacent filters sum to 1.0 between centers.
    """
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        lo, center, hi = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (fft_freqs - lo) / (center - lo)
        falling = (hi - fft_freqs) / (hi - center)
        fb[m] = np.maximum(0.0, np.minimum(rising, falling))
    return fb.astype(np.float32)


def dct_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Orthonormal DCT-II basis, shape (n_out, n_in), as used for MFCCs."""
    n = np.arange(n_in, dtype=np.float64)
    k = np.arange(n_out, dtype=np.float64)[:, None]
    basis = np.sqrt(2.0 / n_in) * np.cos(np.pi * (n + 0.5) * k / n_in)
    basis[0] /= np.sqrt(2.0)
    return basis.astype(np.float32)


@dataclass(frozen=True)
class FeatureConfig:
    """Front-end hyperparameters. ``kind`` is ``logmel`` or ``mfcc``."""

    kind: str = "logmel"
    sample_rate: int = SAMPLE_RATE
    clip_seconds: float = 1.0
    window_ms: float = 30.0
    hop_ms: float = 10.0
    n_fft: int = 512
    n_mels: int = 40
    n_mfcc: int = 10
    fmin_hz: float = 20.0
    fmax_hz: float = 4000.0
    log_offset: float = 1e-6

    @property
    def clip_samples(self) -> int:
        return int(round(self.clip_seconds * self.sample_rate))

    @property
    def win_length(self) -> int:
        return int(round(self.window_ms * self.sample_rate / 1000.0))

    @property
    def hop_length(self) -> int:
        return int(round(self.hop_ms * self.sample_rate / 1000.0))

    @property
    def n_frames(self) -> int:
        padded = self.clip_samples + (self.n_fft - self.win_length)
        return 1 + (padded - self.n_fft) // self.hop_length

    @property
    def n_features(self) -> int:
        return self.n_mels if self.kind == "logmel" else self.n_mfcc

    @property
    def shape(self) -> tuple[int, int]:
        """(frames, features) of one clip."""
        return (self.n_frames, self.n_features)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> FeatureConfig:
        return cls(**d)


class FrontEnd(nn.Module):
    """Waveform batch (B, N) in [-1, 1] to features (B, frames, n_features).

    The buffers (window, filterbank, DCT basis) are constants derived from the
    config, so the module has no trainable state and the same config always
    produces the same arithmetic.
    """

    def __init__(self, cfg: FeatureConfig):
        super().__init__()
        if cfg.kind not in ("logmel", "mfcc"):
            raise ValueError(f"unknown feature kind {cfg.kind!r}")
        if cfg.win_length > cfg.n_fft:
            raise ValueError("window longer than n_fft")
        self.cfg = cfg
        self.register_buffer("window", torch.hann_window(cfg.win_length, periodic=True))
        fb = mel_filterbank(cfg.n_fft, cfg.n_mels, cfg.sample_rate, cfg.fmin_hz, cfg.fmax_hz)
        self.register_buffer("mel_fb", torch.from_numpy(fb))
        if cfg.kind == "mfcc":
            self.register_buffer("dct", torch.from_numpy(dct_matrix(cfg.n_mels, cfg.n_mfcc)))
        self.pad = (cfg.n_fft - cfg.win_length) // 2

    def forward(self, wav: Tensor) -> Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        cfg = self.cfg
        x = torch.nn.functional.pad(wav, (self.pad, self.pad))
        spec = torch.stft(
            x,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=self.window,
            center=False,
            return_complex=True,
        )  # (B, n_fft // 2 + 1, frames)
        power = spec.real.square() + spec.imag.square()
        mel = torch.einsum("mf,bft->btm", self.mel_fb, power)
        feats = torch.log(mel + cfg.log_offset)
        if cfg.kind == "mfcc":
            feats = feats @ self.dct.T
        return feats


def pcm16_to_float(x: np.ndarray | Tensor) -> Tensor:
    """Int16 PCM to float32 in [-1, 1), the scale every stage of the project uses."""
    if isinstance(x, np.ndarray):
        x = np.array(x, dtype=np.int16, copy=True)  # memmap slices are read-only
    t = torch.as_tensor(x)
    return t.to(torch.float32) / 32768.0
