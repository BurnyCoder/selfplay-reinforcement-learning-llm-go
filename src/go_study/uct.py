"""Compile the small native UCT baseline on demand. No model or training data is used."""
import ctypes as c
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

from .go import KOMI
from .registry import DESIGN, ROOT, digest


@cache
def library():
    """Name binaries by source contents. ctypes.CDLL releases the GIL during a game tree.

    https://docs.python.org/3/library/ctypes.html#ctypes.CDLL
    """
    source = Path(__file__).with_name("uct.cpp")
    folder = ROOT / ".runtime"
    folder.mkdir(exist_ok=True)
    file = folder / ("uct-" + digest(source)[:20] + (".dll" if os.name == "nt" else ".so"))
    if not file.exists():
        compiler = shutil.which("g++")
        if not compiler:
            raise OSError("Install a 64-bit GCC with unsigned __int128 support and put g++ on PATH")
        tmp = file.with_suffix(f".{os.getpid()}.tmp")
        flags = ["-static"] if os.name == "nt" else ["-fPIC"]
        subprocess.run([compiler, "-O3", "-march=native", "-std=c++17", "-shared", *flags,
                        str(source), "-o", str(tmp)], check=True)
        tmp.replace(file)
    dll = c.CDLL(str(file))
    integers = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    dll.analyze.argtypes = [c.c_int, c.c_int, integers, c.c_int, c.c_uint64, c.c_int, integers]
    dll.analyze.restype = c.c_int
    return dll


def _call(state, seed, trials):
    """Send the entire legal history across the ABI. A negative sentinel means bad input."""
    moves = np.asarray(state.moves, dtype=np.int32)
    result = np.zeros(state.pass_move+1, dtype=np.int32)
    value = library().analyze(state.size, KOMI[state.size], moves, len(moves), seed, trials, result)
    if value == -9999:
        raise ValueError("Native referee rejected the game")
    return value, result


def inspect_native(state):
    """Expose the native legal mask and area score for differential testing."""
    margin, mask = _call(state, 0, 0)
    return mask.astype(bool), margin


def uct(state, seed):
    """Return a most-visited legal action and all root counts including pass."""
    trials = DESIGN["evaluation"]["uct_simulations"]
    move, visits = _call(state, seed, trials)
    if (not state.legal[move] or visits[move] != visits.max() or visits.sum() != trials
            or visits[~state.legal].any()):
        raise RuntimeError("Invalid UCT root")
    return move, visits.tolist()
