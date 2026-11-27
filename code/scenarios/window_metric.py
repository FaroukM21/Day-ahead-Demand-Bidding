import numpy as np

from getCurtailmentWindow import getPlneModulationWindows

T = 96
CURTAIL, PREHEAT, CONFORT = 0, 1, -1
TYPE_NAMES = ("curtail", "preheat", "confort")


def windows_to_seq(windows, T=T):
    seq = np.full(T, CONFORT, dtype=np.int8)
    for start, (attr, dur) in windows.items():
        seq[start:start + dur] = attr
    return seq


def profile_seq(spot, BVF, preheat=2, max_windows=3):
    return windows_to_seq(getPlneModulationWindows(list(spot), preheat=preheat,
                                                    BVF=BVF,
                                                    max_windows=max_windows), T)


def window_distance(seq_a, seq_b):
    diff = seq_a != seq_b
    detail = {}
    for name, attr in (("curtail", CURTAIL), ("preheat", PREHEAT),
                       ("confort", CONFORT)):
        detail[name] = int(np.count_nonzero(diff & ((seq_a == attr)
                                                    | (seq_b == attr))))
    return int(diff.sum()), detail


class SeqCache:
    def __init__(self, BVF, preheat=2, max_windows=3):
        self.BVF = BVF
        self.preheat = preheat
        self.max_windows = max_windows
        self._cache = {}
        self.n_solved = 0

    def get(self, spot):
        key = np.asarray(spot, dtype=np.float64).round(6).tobytes()
        if key not in self._cache:
            self._cache[key] = profile_seq(spot, self.BVF, self.preheat,
                                           self.max_windows)
            self.n_solved += 1
        return self._cache[key]


def min_distance(seq_target, seqs):
    best, best_i, best_d = None, None, None
    for i, s in enumerate(seqs):
        d, det = window_distance(seq_target, s)
        if best is None or d < best:
            best, best_i, best_d = d, i, det
    return best, best_i, best_d
