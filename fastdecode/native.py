"""The native CTC decoder: `ctc_beam.cpp`, compiled on first use and driven through ctypes.

`NativeLM` reads an ARPA language model; `NativeDecoder.decode` runs the beam search of `pyctcdecode` (with KenLM)
over a batch of lines on a thread pool inside this process.  The log-probabilities are float32, (time, classes), in
visual order; the texts come back in visual order too, as `pyctcdecode.decode_batch` would give them.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "_build"
SOURCE = ROOT / "ctc_beam.cpp"
OUT_STRIDE = 8192  # bytes reserved per line's text


def _compile(so: Path) -> None:
    BUILD.mkdir(exist_ok=True)
    base = [os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-fPIC", "-shared", "-pthread"]
    for flags in (["-march=native"], []):
        command = [*base, *flags, "-o", str(so), str(SOURCE)]
        if subprocess.run(command, capture_output=True).returncode == 0:
            return
    sys.exit(f"fastdecode: cannot compile {SOURCE} with `{command}`")


def _library() -> ctypes.CDLL:
    so = BUILD / "ctc_beam.so"
    if not so.exists() or so.stat().st_mtime < SOURCE.stat().st_mtime:
        _compile(so)
    lib = ctypes.CDLL(str(so))
    lib.fd_lm_load.restype = ctypes.c_void_p
    lib.fd_lm_load.argtypes = [ctypes.c_char_p]
    lib.fd_lm_free.argtypes = [ctypes.c_void_p]
    lib.fd_lm_score.restype = ctypes.c_double
    lib.fd_lm_score.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.fd_decoder_new.restype = ctypes.c_void_p
    lib.fd_decoder_new.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.fd_decoder_free.argtypes = [ctypes.c_void_p]
    lib.fd_decode_batch.restype = ctypes.c_int
    lib.fd_decode_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
    ]
    return lib


class NativeLM:
    """A word-level n-gram LM read from an ARPA file."""

    def __init__(self, arpa: str | Path):
        self.lib = _library()
        self.arpa = str(arpa)
        self.handle = self.lib.fd_lm_load(self.arpa.encode())
        if not self.handle:
            raise RuntimeError(f"fastdecode: cannot load {arpa}")

    def score(self, words: list[str] | str, bos: bool = True, eos: bool = True) -> float:
        """log10 probability of the word sequence (what `kenlm.Model.score` returns)."""
        text = " ".join(words) if not isinstance(words, str) else words
        return self.lib.fd_lm_score(self.handle, text.encode(), bos, eos)

    def close(self) -> None:
        if self.handle:
            self.lib.fd_lm_free(self.handle)
            self.handle = None


class NativeDecoder:
    """CTC beam search with `lm` over an alphabet whose class 0 is the blank (`labels`, as `trainer.eval_lm` builds it)."""

    def __init__(self, lm: NativeLM, labels: list[str]):
        self.lib, self.lm = lm.lib, lm
        encoded = [label.encode() for label in labels[1:]]
        self.handle = self.lib.fd_decoder_new(
            lm.handle, (ctypes.c_char_p * len(encoded))(*encoded), (ctypes.c_int * len(encoded))(*map(len, encoded)), len(encoded)
        )
        if not self.handle:
            raise RuntimeError("fastdecode: the alphabet has no space")

    def close(self) -> None:
        if self.handle:
            self.lib.fd_decoder_free(self.handle)
            self.handle = None

    def decode(self, pieces: list[np.ndarray], beam_width: int = 50, beam_prune_logp: float = -10.0,
               token_min_logp: float = -5.0, alpha: float = 0.5, beta: float = 4.0, unk_score_offset: float = -1.0,
               threads: int = 0) -> list[str]:
        """The best text of every line. `pieces[i]`: float32 (frames, classes) log-probabilities of line i."""
        lengths = np.fromiter((len(p) for p in pieces), np.int32, len(pieces))
        out = ctypes.create_string_buffer(len(pieces) * OUT_STRIDE)
        if len(pieces) == 0:
            return []
        data, t_max = _stack(pieces, int(lengths.max())), int(lengths.max())
        code = self.lib.fd_decode_batch(
            self.handle, data.ctypes.data, len(pieces), t_max, data.shape[2], lengths.ctypes.data, beam_width,
            beam_prune_logp, token_min_logp, alpha, beta, unk_score_offset, threads, out, OUT_STRIDE
        )
        if code:
            raise ValueError("fastdecode: bad batch for the native decoder")
        base = ctypes.addressof(out)
        return [ctypes.string_at(base + i * OUT_STRIDE).decode() for i in range(len(pieces))]

    def decode_batch(self, data: np.ndarray, lengths: np.ndarray, **options) -> list[str]:
        """`data`: float32 (lines, frames, classes), C-contiguous; `lengths`: the valid frames of each line."""
        n, t_max, classes = data.shape
        lengths = np.ascontiguousarray(lengths, np.int32)
        out = ctypes.create_string_buffer(n * OUT_STRIDE)
        code = self.lib.fd_decode_batch(
            self.handle, data.ctypes.data, n, t_max, classes, lengths.ctypes.data, options.pop("beam_width", 50),
            options.pop("beam_prune_logp", -10.0), options.pop("token_min_logp", -5.0), options.pop("alpha", 0.5),
            options.pop("beta", 4.0), options.pop("unk_score_offset", -1.0), options.pop("threads", 0), out, OUT_STRIDE
        )
        if code:
            raise ValueError("fastdecode: bad batch for the native decoder")
        base = ctypes.addressof(out)
        return [ctypes.string_at(base + i * OUT_STRIDE).decode() for i in range(n)]


def _stack(pieces: list[np.ndarray], t_max: int) -> np.ndarray:
    data = np.zeros((len(pieces), t_max, pieces[0].shape[1]), np.float32)
    for row, piece in enumerate(pieces):
        data[row, : len(piece)] = piece
    return data
