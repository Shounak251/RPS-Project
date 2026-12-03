# %% [section:imports]
# ---------------------------------------------------------------------------
# Imports and global configuration
# ---------------------------------------------------------------------------
import os
os.environ.setdefault("GLOG_minloglevel", "2")        # silence MediaPipe C++ info logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys, time, json, math, glob, hashlib, platform, warnings, urllib.request
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects
from scipy import optimize, stats
from PIL import Image, ImageFilter, ImageEnhance

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

# All paths are relative to the folder that contains this notebook.
PROJECT_DIR = Path.cwd()
MODEL_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data"
SAMPLE_DIR = PROJECT_DIR / "sample_images"
OUTPUT_DIR = PROJECT_DIR / "outputs"
for _d in (MODEL_DIR, DATA_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 3350                      # global seed for every reproducible experiment
HAND_MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
HAND_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

import contextlib


@contextlib.contextmanager
def quiet_native_stderr():
    """Temporarily silence log lines that MediaPipe's C++ core writes straight to
    file descriptor 2 (they would otherwise clutter the notebook output).
    Python exceptions are unaffected."""
    try:
        sys.stderr.flush()
        saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
    except OSError:                       # no usable fd 2: just run normally
        yield
        return
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved); os.close(devnull)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_hand_model(path: Path = HAND_MODEL_PATH) -> Path:
    """Make sure the official MediaPipe model bundle is present and intact.
    Downloads it from Google's model store the first time if it is missing."""
    if not path.exists():
        print(f"Downloading MediaPipe hand model to {path} ...")
        urllib.request.urlretrieve(HAND_MODEL_URL, path)
    digest = sha256_of(path)
    if digest != HAND_MODEL_SHA256:
        warnings.warn(f"Unexpected SHA-256 for {path.name}: {digest}. "
                      "The file may be a different model version.")
    return path


# Capture-setup assumption (see Methods): camera looks down on the table with the
# top of the image pointing toward the opponent, and the image is NOT mirrored.
CAMERA_MIRRORED = False


# %% [section:style]
# ---------------------------------------------------------------------------
# Figure style: clean straight lines, black and white, DejaVu Sans
# ---------------------------------------------------------------------------
from cycler import cycler

HATCHES = ["", "//", "..", "xx", "\\\\", "oo", "--", "++"]
LINESTYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def use_report_style():
    """Apply the clean, black-and-white matplotlib style used by every figure."""
    plt.rcdefaults()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": "black",
        "axes.linewidth": 1.2,
        "axes.prop_cycle": cycler(color=["black"]),
        "axes.unicode_minus": False,
        "image.cmap": "Greys",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 100,
        "legend.frameon": True,
        "legend.edgecolor": "black",
        "path.effects": [],          # no white halo, so white text on dark cells stays readable
    })


def bw_bar(ax, x, heights, i=0, width=0.8, **kw):
    """Bar chart in black and white: white fill, black edge, hatch pattern i."""
    return ax.bar(x, heights, width=width, color="white", edgecolor="black",
                  hatch=HATCHES[i % len(HATCHES)], linewidth=1.2, **kw)


# %% [section:game]
# ---------------------------------------------------------------------------
# Game theory engine for RPS-1
# ---------------------------------------------------------------------------
SHAPES = ("R", "P", "S")
SHAPE_NAMES = {"R": "Rock", "P": "Paper", "S": "Scissors"}
NAME_TO_CODE = {"rock": "R", "paper": "P", "scissors": "S"}
BEATS = {"R": "S", "P": "R", "S": "P"}          # key beats value


def rps_payoff(a: str, b: str) -> int:
    """Payoff to the player who keeps shape a against shape b: +1 win, 0 tie, -1 loss."""
    if a == b:
        return 0
    return 1 if BEATS[a] == b else -1


def unique_in_order(seq: Sequence[str]) -> List[str]:
    out = []
    for s in seq:
        if s not in out:
            out.append(s)
    return out


def stage2_matrix(my_hands: Sequence[str], opp_hands: Sequence[str]):
    """Stage-2 payoff matrix for the row player (self).

    Rows are the distinct shapes self can keep, columns the distinct shapes the
    opponent can keep. Identical-shape displays collapse to a single row/column,
    so the function also covers 1x2, 2x1 and 1x1 games.
    """
    rows, cols = unique_in_order(my_hands), unique_in_order(opp_hands)
    A = np.array([[rps_payoff(r, c) for c in cols] for r in rows], dtype=float)
    return rows, cols, A


@dataclass
class GameSolution:
    rows: List[str]
    cols: List[str]
    A: np.ndarray
    x: np.ndarray          # row player's optimal mixed strategy
    y: np.ndarray          # column player's optimal mixed strategy
    value: float           # game value to the row player
    method: str
    pure: bool

    def row_probs(self) -> Dict[str, float]:
        return {r: float(p) for r, p in zip(self.rows, self.x)}

    def col_probs(self) -> Dict[str, float]:
        return {c: float(q) for c, q in zip(self.cols, self.y)}


def solve_zero_sum_lp(A: np.ndarray) -> GameSolution:
    """Solve a finite two-player zero-sum matrix game by linear programming.

    Row player:  maximise v  s.t.  A^T x >= v 1,  sum(x) = 1,  x >= 0.
    Column player: minimise w  s.t.  A y <= w 1,  sum(y) = 1,  y >= 0.
    Both programs are solved with the HiGHS solver; by LP duality v = w.
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    # Row player: variables [x_1..x_m, v]; minimise -v.
    c = np.r_[np.zeros(m), -1.0]
    A_ub = np.c_[-A.T, np.ones(n)]                 # v - sum_i A_ij x_i <= 0
    A_eq = np.r_[np.ones(m), 0.0][None, :]
    bounds = [(0, None)] * m + [(None, None)]
    r = optimize.linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=A_eq, b_eq=[1.0],
                         bounds=bounds, method="highs")
    if not r.success:
        raise RuntimeError(f"Row LP failed: {r.message}")
    x, v = r.x[:m], r.x[m]
    # Column player: variables [y_1..y_n, w]; minimise w.
    c2 = np.r_[np.zeros(n), 1.0]
    A_ub2 = np.c_[A, -np.ones(m)]                  # sum_j A_ij y_j - w <= 0
    A_eq2 = np.r_[np.ones(n), 0.0][None, :]
    bounds2 = [(0, None)] * n + [(None, None)]
    r2 = optimize.linprog(c2, A_ub=A_ub2, b_ub=np.zeros(m), A_eq=A_eq2, b_eq=[1.0],
                          bounds=bounds2, method="highs")
    if not r2.success:
        raise RuntimeError(f"Column LP failed: {r2.message}")
    y, w = r2.x[:n], r2.x[n]
    x = np.clip(x, 0, None); x /= x.sum()
    y = np.clip(y, 0, None); y /= y.sum()
    pure = bool(np.isclose(x.max(), 1.0) and np.isclose(y.max(), 1.0))
    value = float(np.round(0.5 * (v + w), 12)) + 0.0          # + 0.0 turns -0.0 into 0.0
    return GameSolution([], [], A, x, y, value, "linear programming", pure)


def solve_2x2_closed_form(A: np.ndarray) -> GameSolution:
    """Closed-form solution of a 2x2 zero-sum game (lecture method, generalised).

    1. If max-min of rows equals min-max of columns there is a saddle point and
       pure strategies are optimal.
    2. Otherwise both players mix, and each mixes so the opponent is indifferent:
         p = (d - c) / D,  q = (d - b) / D,  v = (ad - bc) / D,  D = a - b - c + d
       where A = [[a, b], [c, d]], p = P(row 1), q = P(column 1).
    Degenerate shapes (1x1, 1x2, 2x1) are handled as pure-strategy games.
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    maximin = A.min(axis=1).max()
    minimax = A.max(axis=0).min()
    if np.isclose(maximin, minimax):
        i = int(np.argmax(A.min(axis=1)))
        j = int(np.argmin(A.max(axis=0)))
        x = np.eye(m)[i]; y = np.eye(n)[j]
        return GameSolution([], [], A, x, y, float(maximin) + 0.0, "saddle point (pure)", True)
    if (m, n) != (2, 2):
        raise ValueError("Closed form only covers 2x2 games without a saddle point")
    (a, b), (c, d) = A
    D = a - b - c + d
    p = (d - c) / D
    q = (d - b) / D
    v = (a * d - b * c) / D
    return GameSolution([], [], A, np.array([p, 1 - p]), np.array([q, 1 - q]), float(v),
                        "equalising mixed strategy (closed form)", False)


def solve_stage2(my_hands: Sequence[str], opp_hands: Sequence[str], method: str = "lp") -> GameSolution:
    rows, cols, A = stage2_matrix(my_hands, opp_hands)
    sol = solve_zero_sum_lp(A) if method == "lp" else solve_2x2_closed_form(A)
    sol.rows, sol.cols = rows, cols
    return sol


def exploitability(sol: GameSolution) -> Tuple[float, float]:
    """How much each player could gain by deviating from the computed strategies.

    Returns (row_gap, col_gap). Both are 0 (up to rounding) at a Nash equilibrium:
    row_gap = best pure row payoff vs y minus x^T A y;
    col_gap = x^T A y minus worst-for-row pure column payoff vs x.
    """
    A, x, y = sol.A, sol.x, sol.y
    v = x @ A @ y
    return float((A @ y).max() - v), float(v - (x @ A).min())


# Unordered Stage-1 displays: three identical pairs and three distinct pairs.
PAIRS = ["RR", "PP", "SS", "RP", "RS", "PS"]
ORDERED_PAIRS = ["".join(p) for p in product(SHAPES, repeat=2)]   # 9 ordered displays


def canonical_pair(pair: Sequence[str]) -> str:
    """Map an ordered display (e.g. 'PR') to its unordered label (e.g. 'RP')."""
    order = {"R": 0, "P": 1, "S": 2}
    return "".join(sorted(pair, key=order.get))


def stage1_matrix(pairs: Sequence[str] = PAIRS) -> np.ndarray:
    """Matrix of Stage-2 subgame values (backward induction)."""
    return np.array([[solve_stage2(a, b).value for b in pairs] for a in pairs])


def iterated_dominance(A: np.ndarray, labels: Sequence[str]):
    """Iterated elimination of weakly dominated strategies in a symmetric zero-sum game.

    A row is removed if another remaining row is >= everywhere and > somewhere
    (over remaining columns). Columns are removed symmetrically for the minimiser.
    Returns the surviving labels and a log of eliminations.
    """
    rows = list(range(len(labels))); cols = list(range(len(labels)))
    log = []
    changed = True
    while changed:
        changed = False
        for i in list(rows):
            for k in rows:
                if k == i:
                    continue
                ri, rk = A[i, cols], A[k, cols]
                if np.all(rk >= ri - 1e-12) and np.any(rk > ri + 1e-12):
                    log.append(f"row {labels[i]} is dominated by row {labels[k]}")
                    rows.remove(i); changed = True
                    break
            if changed:
                break
        if changed:
            continue
        for j in list(cols):
            for k in cols:
                if k == j:
                    continue
                cj, ck = A[rows, j], A[rows, k]
                if np.all(ck <= cj + 1e-12) and np.any(ck < cj - 1e-12):
                    log.append(f"column {labels[j]} is dominated by column {labels[k]}")
                    cols.remove(j); changed = True
                    break
            if changed:
                break
    return [labels[i] for i in rows], [labels[j] for j in cols], log


@dataclass
class Recommendation:
    my_hands: Tuple[str, str]           # (player's LEFT hand, player's RIGHT hand)
    opp_hands: Tuple[str, str]          # opponent shapes, image-left then image-right
    solution: GameSolution
    hand_probs: Tuple[float, float]     # probability of retaining LEFT / RIGHT hand
    keep_index: int                     # 0 = keep LEFT hand, 1 = keep RIGHT hand
    keep_shape: str
    withdraw_shape: str
    value: float

    def describe(self) -> str:
        side = ["LEFT", "RIGHT"][self.keep_index]
        other = ["LEFT", "RIGHT"][1 - self.keep_index]
        return (f"KEEP your {side} hand ({SHAPE_NAMES[self.keep_shape]}), "
                f"WITHDRAW your {other} hand ({SHAPE_NAMES[self.withdraw_shape]})")


def recommend(my_hands: Sequence[str], opp_hands: Sequence[str],
              rng: np.random.Generator) -> Recommendation:
    """Solve the Stage-2 game and SAMPLE which physical hand to keep.

    The mixed strategy is implemented by drawing from the optimal distribution,
    never by taking the most likely option. If both of the player's hands show
    the same shape the choice is strategically irrelevant, so either hand is kept
    with probability 1/2 (this also avoids a physical 'tell').
    """
    my_hands = tuple(my_hands); opp_hands = tuple(opp_hands)
    sol = solve_stage2(my_hands, opp_hands)
    probs = sol.row_probs()
    if my_hands[0] == my_hands[1]:
        hand_probs = (0.5, 0.5)
    else:
        hand_probs = (probs[my_hands[0]], probs[my_hands[1]])
    keep = int(rng.choice(2, p=np.array(hand_probs) / sum(hand_probs)))
    return Recommendation(my_hands, opp_hands, sol, hand_probs, keep,
                          my_hands[keep], my_hands[1 - keep], sol.value)


# %% [section:policies]
# ---------------------------------------------------------------------------
# Strategy policies used in simulations (perception-free strategy testing)
# ---------------------------------------------------------------------------
class Stage2Policy:
    """A Stage-2 policy maps (own display, opponent display) to a distribution
    over the shapes it may keep."""
    name = "policy"

    def dist(self, mine: Sequence[str], opp: Sequence[str]) -> Dict[str, float]:
        raise NotImplementedError

    def act(self, mine, opp, rng) -> str:
        d = self.dist(mine, opp)
        keys = list(d)
        p = np.array([d[k] for k in keys]); p = p / p.sum()
        return keys[int(rng.choice(len(keys), p=p))]

    def observe(self, mine, opp, opp_kept):    # hook for learning policies
        pass

    def reset(self):
        pass


class NashPolicy(Stage2Policy):
    name = "Nash (mixed)"

    def __init__(self):
        self._cache = {}

    def dist(self, mine, opp):
        key = (tuple(mine), tuple(opp))
        if key not in self._cache:
            self._cache[key] = solve_stage2(mine, opp).row_probs()
        return self._cache[key]


class SafePolicy(Stage2Policy):
    """Pure maximin: keep the shape whose worst case is best ('never lose' when possible).
    Ties are broken toward the higher average payoff."""
    name = "Safe pure (never lose)"

    def dist(self, mine, opp):
        rows, cols, A = stage2_matrix(mine, opp)
        score = A.min(axis=1) + 1e-3 * A.mean(axis=1)
        return {rows[int(np.argmax(score))]: 1.0}


class UniformPolicy(Stage2Policy):
    name = "Uniform random"

    def dist(self, mine, opp):
        rows = unique_in_order(mine)
        return {r: 1.0 / len(rows) for r in rows}


class GreedyPolicy(Stage2Policy):
    """Keep the shape with the best payoff against an opponent who keeps either hand
    with probability 1/2 (a 'naive expected value' player)."""
    name = "Greedy vs 50/50"

    def dist(self, mine, opp):
        rows = unique_in_order(mine)
        ev = [0.5 * rps_payoff(r, opp[0]) + 0.5 * rps_payoff(r, opp[1]) for r in rows]
        return {rows[int(np.argmax(ev))]: 1.0}


class BestResponsePolicy(Stage2Policy):
    """Oracle exploiter: knows the opponent's mixed strategy (not its coin flips)
    and always plays a pure best response to it."""

    def __init__(self, target: Stage2Policy):
        self.target = target
        self.name = f"Best response to {target.name}"

    def dist(self, mine, opp):
        q = self.target.dist(opp, mine)          # opponent's distribution
        rows = unique_in_order(mine)
        ev = [sum(p * rps_payoff(r, c) for c, p in q.items()) for r in rows]
        return {rows[int(np.argmax(ev))]: 1.0}


class FictitiousPlayPolicy(Stage2Policy):
    """Adaptive learner: counts how often the opponent kept each shape in each
    situation (Laplace prior) and best-responds to the empirical frequencies."""
    name = "Adaptive learner"

    def __init__(self):
        self.counts = {}

    def reset(self):
        self.counts = {}

    def dist(self, mine, opp):
        key = (canonical_pair(opp), canonical_pair(mine))
        c = self.counts.get(key, {s: 1.0 for s in unique_in_order(opp)})
        tot = sum(c.values())
        rows = unique_in_order(mine)
        ev = [sum(n / tot * rps_payoff(r, s) for s, n in c.items()) for r in rows]
        best = max(ev)
        winners = [r for r, e in zip(rows, ev) if abs(e - best) < 1e-12]
        return {r: 1.0 / len(winners) for r in winners}

    def observe(self, mine, opp, opp_kept):
        key = (canonical_pair(opp), canonical_pair(mine))
        c = self.counts.setdefault(key, {s: 1.0 for s in unique_in_order(opp)})
        c[opp_kept] = c.get(opp_kept, 1.0) + 1.0


class Stage1Policy:
    name = "stage1"

    def dist(self) -> Dict[str, float]:          # distribution over ORDERED displays
        raise NotImplementedError

    def act(self, rng) -> Tuple[str, str]:
        d = self.dist(); keys = list(d)
        p = np.array([d[k] for k in keys]); p = p / p.sum()
        k = keys[int(rng.choice(len(keys), p=p))]
        return (k[0], k[1])


class NashStage1(Stage1Policy):
    """Equilibrium display: RP, RS, PS each with probability 1/3, hand order random."""
    name = "Nash display"

    def dist(self):
        return {k: (1 / 6 if k[0] != k[1] else 0.0) for k in ORDERED_PAIRS}


class UniformStage1(Stage1Policy):
    """Naive display: each hand independently uniform (identical pairs 1/3 of the time)."""
    name = "Uniform display"

    def dist(self):
        return {k: 1 / 9 for k in ORDERED_PAIRS}


class BiasedStage1(Stage1Policy):
    """A human-like bias: shows Rock+Paper half the time, otherwise uniform over 9."""
    name = "Biased display (RP-heavy)"

    def dist(self):
        d = {k: 0.5 / 9 for k in ORDERED_PAIRS}
        d["RP"] += 0.25; d["PR"] += 0.25
        return d


def exact_round_value(s1_me: Stage1Policy, s2_me: Stage2Policy,
                      s1_opp: Stage1Policy, s2_opp: Stage2Policy) -> float:
    """Exact expected payoff per round for stationary policies (full enumeration)."""
    total = 0.0
    for a, pa in s1_me.dist().items():
        if pa == 0:
            continue
        for b, pb in s1_opp.dist().items():
            if pb == 0:
                continue
            dm, do = s2_me.dist(a, b), s2_opp.dist(b, a)
            ev = sum(p * q * rps_payoff(r, c) for r, p in dm.items() for c, q in do.items())
            total += pa * pb * ev
    return total


def simulate_rounds(s1_me, s2_me, s1_opp, s2_opp, n_rounds, rng, fixed=None):
    """Monte Carlo simulation of n_rounds independent RPS-1 rounds.

    fixed=(my_display, opp_display) holds the Stage-1 displays fixed to test a
    single Stage-2 subgame. Returns an array of per-round payoffs to 'me'.
    """
    s2_me.reset(); s2_opp.reset()
    pay = np.empty(n_rounds)
    for t in range(n_rounds):
        if fixed is None:
            a, b = s1_me.act(rng), s1_opp.act(rng)
        else:
            a, b = fixed
        r = s2_me.act(a, b, rng)
        c = s2_opp.act(b, a, rng)
        pay[t] = rps_payoff(r, c)
        s2_me.observe(a, b, c)
        s2_opp.observe(b, a, r)
    return pay


def mean_ci(x: np.ndarray, conf: float = 0.95) -> Tuple[float, float, float]:
    """Sample mean with a t-based confidence interval (returns mean, low, high)."""
    x = np.asarray(x, dtype=float)
    m = x.mean()
    if len(x) < 2:
        return m, m, m
    h = stats.t.ppf(0.5 + conf / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def wilson_ci(k: int, n: int, conf: float = 0.95) -> Tuple[float, float, float]:
    """Wilson score interval for a binomial proportion (better than the normal
    approximation for small n or proportions near 0 or 1)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


# %% [section:perception]
# ---------------------------------------------------------------------------
# Perception: hand detection and 21-point landmarks with MediaPipe
# ---------------------------------------------------------------------------
LANDMARK_NAMES = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"]
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


@dataclass
class HandObservation:
    lm: np.ndarray                  # (21, 3) image landmarks in pixels (x, y, relative z)
    world: np.ndarray               # (21, 3) metric 3D landmarks (metres, hand-centred)
    handedness: str                 # MediaPipe label (see notes on reliability)
    handedness_score: float
    source: str = "full"            # which detection pass produced it
    upness: float = 0.0             # cos(angle between wrist->middle-MCP and image-up)
    player: str = ""                # 'self' or 'opp'
    image_side: str = ""            # 'left' or 'right' within the player's pair (image x)
    physical_side: str = ""         # the player's own LEFT/RIGHT hand
    shape: str = ""                 # 'R', 'P' or 'S'
    shape_probs: Optional[np.ndarray] = None
    confidence: float = 0.0

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        x0, y0 = self.lm[:, 0].min(), self.lm[:, 1].min()
        x1, y1 = self.lm[:, 0].max(), self.lm[:, 1].max()
        return float(x0), float(y0), float(x1), float(y1)

    @property
    def palm_centre(self) -> np.ndarray:
        return self.lm[[0, 5, 9, 13, 17], :2].mean(axis=0)


def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _containment(a, b) -> float:
    """Intersection divided by the smaller box area: close to 1 when one box lies
    inside the other (e.g. a partial hand found in a tile that cuts the hand)."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def _same_hand(a, b, iou_thr: float) -> bool:
    return _iou(a, b) > iou_thr or _containment(a, b) > 0.6


class HandDetector:
    """MediaPipe Hand Landmarker wrapper with tiled test-time augmentation.

    Each detection pass looks at a region of the image, optionally rotated by
    180 degrees so that the opponent's upside-down hands appear upright, and
    the landmarks are mapped back to original pixel coordinates.
      'single'  : the whole image only (plain MediaPipe)
      'halves'  : whole image + top 60 % rotated + bottom 60 %
      'quads'   : 'halves' + four overlapping 60 % x 60 % quadrants
    Duplicates are merged by greedy non-maximum suppression on landmark boxes
    (overlap measured by IoU and by containment), preferring hands found by
    several passes, then larger boxes, then higher scores.
    preblur_sigma > 0 applies a Gaussian low-pass filter first (helps with
    sensor noise, see Section 4.5.1).
    """
    PASSES = {
        "full":    ((0.0, 0.0, 1.0, 1.0), False),
        "top_up":  ((0.0, 0.0, 1.0, 0.6), True),
        "bottom":  ((0.0, 0.4, 1.0, 1.0), False),
        "tl_up":   ((0.0, 0.0, 0.6, 0.6), True),
        "tr_up":   ((0.4, 0.0, 1.0, 0.6), True),
        "bl":      ((0.0, 0.4, 0.6, 1.0), False),
        "br":      ((0.4, 0.4, 1.0, 1.0), False),
    }
    CONFIGS = {"single": ["full"],
               "halves": ["full", "top_up", "bottom"],
               "quads": ["full", "top_up", "bottom", "tl_up", "tr_up", "bl", "br"]}

    def __init__(self, model_path: Path = HAND_MODEL_PATH, num_hands: int = 4,
                 min_detection_confidence: float = 0.3, min_presence_confidence: float = 0.3,
                 config: str = "quads", nms_iou: float = 0.3, preblur_sigma: float = 0.0):
        self.model_path = Path(model_path)
        self.num_hands = num_hands
        self.preblur_sigma = preblur_sigma      # Gaussian pre-filter, in pixels at 960 px image width
        self.passes = self.CONFIGS[config]
        self.config = config
        self.nms_iou = nms_iou
        self._landmarkers = {}
        for k in sorted({num_hands, 2}):
            opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=k,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=0.5)
            with quiet_native_stderr():
                self._landmarkers[k] = mp_vision.HandLandmarker.create_from_options(opts)

    def close(self):
        for lmk in self._landmarkers.values():
            lmk.close()
        self._landmarkers = {}

    def _run(self, rgb, k, x0, y0, rot180, source):
        if rot180:
            rgb = rgb[::-1, ::-1]
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        with quiet_native_stderr():
            res = self._landmarkers[k].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        out = []
        for lms, wlms, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            lm = np.array([[p.x * w, p.y * h, p.z * w] for p in lms])
            wl = np.array([[p.x, p.y, p.z] for p in wlms])
            if rot180:
                lm[:, 0] = w - lm[:, 0]
                lm[:, 1] = h - lm[:, 1]
                wl[:, :2] *= -1
            lm[:, 0] += x0
            lm[:, 1] += y0
            out.append(HandObservation(lm, wl, hd[0].category_name, float(hd[0].score), source))
        return out

    def detect(self, rgb: np.ndarray) -> List[HandObservation]:
        rgb = np.ascontiguousarray(rgb[..., :3].astype(np.uint8))
        H, W = rgb.shape[:2]
        if self.preblur_sigma > 0:
            # Mild low-pass filter against sensor noise; sigma scales with image size.
            rgb = cv2.GaussianBlur(rgb, (0, 0), self.preblur_sigma * max(H, W) / 960.0)
        cands = []
        for name in self.passes:
            (fx0, fy0, fx1, fy1), rot = self.PASSES[name]
            x0, y0, x1, y1 = int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H)
            k = self.num_hands if name == "full" else 2
            cands += self._run(rgb[y0:y1, x0:x1], k, x0, y0, rot, name)
        if not cands:
            return []
        votes = [sum(_same_hand(c.bbox, d.bbox, self.nms_iou) for d in cands) for c in cands]
        area = [(c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]) for c in cands]
        # prefer: found by more passes, then larger (complete) hands, then higher score
        order = np.lexsort(([-c.handedness_score for c in cands], [-a for a in area], [-v for v in votes]))
        kept = []
        for i in order:
            if not any(_same_hand(cands[i].bbox, k.bbox, self.nms_iou) for k in kept):
                kept.append(cands[i])
        return kept[: self.num_hands]


# %% [section:assignment]
# ---------------------------------------------------------------------------
# Player assignment and physical-hand identification
# ---------------------------------------------------------------------------
def hand_upness(lm: np.ndarray) -> float:
    """Cosine of the angle between the wrist -> middle-finger-MCP vector and image 'up'.
    +1: fingers point to the top of the image (upright, own hand)
    -1: fingers point to the bottom of the image (upside down, opponent's hand)."""
    v = lm[9, :2] - lm[0, :2]
    return float(-v[1] / (np.linalg.norm(v) + 1e-9))


def assign_players(hands: List[HandObservation], method: str = "orientation",
                   camera_mirrored: bool = CAMERA_MIRRORED, image_height: Optional[int] = None) -> Dict[str, object]:
    """Split detected hands into own ('self') and opponent ('opp') hands.

    orientation (project rule): a hand whose fingers point up the image
        (upness > 0) is 'self'. With exactly four hands the split is forced to
        two-and-two by ranking upness, which repairs one tilted hand.
    position (baseline rule): hands whose palm centre lies in the lower half
        of the image are 'self' (with four hands: the two lowest).
    Each player's hands are then ordered by image x to find left and right.
    Returns diagnostics: orientation consistency, margin and rule agreement.
    """
    for h in hands:
        h.upness = hand_upness(h.lm)
    info = {"n_hands": len(hands), "ok": False, "margin": float("nan"),
            "orientation_consistent": False, "methods_agree": False}
    if not hands:
        return info
    if len(hands) == 4:
        self_o = set(map(id, sorted(hands, key=lambda h: -h.upness)[:2]))
        self_p = set(map(id, sorted(hands, key=lambda h: -h.palm_centre[1])[:2]))
    else:
        mid = image_height / 2 if image_height else np.median([h.palm_centre[1] for h in hands])
        self_o = {id(h) for h in hands if h.upness > 0}
        self_p = {id(h) for h in hands if h.palm_centre[1] > mid}
    chosen = self_o if method == "orientation" else self_p
    for h in hands:
        h.player = "self" if id(h) in chosen else "opp"
    info["methods_agree"] = self_o == self_p
    ups = [h.upness for h in hands if h.player == "self"]
    downs = [h.upness for h in hands if h.player == "opp"]
    if ups and downs:
        info["orientation_consistent"] = bool(min(ups) > 0 and max(downs) < 0)
        info["margin"] = float(min(min(ups), -max(downs)))
    for player in ("self", "opp"):
        group = sorted([h for h in hands if h.player == player], key=lambda h: h.palm_centre[0])
        sides = ["left", "right"] if len(group) == 2 else (["single"] if len(group) == 1
                                                             else [f"pos{k}" for k in range(len(group))])
        for h, side in zip(group, sides):
            h.image_side = side
            flip = {"left": "right", "right": "left"}
            if player == "self":
                # Top-down camera with image-up = forward: own LEFT hand is on the image left.
                h.physical_side = flip.get(side, side) if camera_mirrored else side
            else:
                # The opponent faces the camera, so their RIGHT hand is on the image left.
                h.physical_side = side if camera_mirrored else flip.get(side, side)
    info["ok"] = (len(hands) == 4 and sum(h.player == "self" for h in hands) == 2)
    return info


# %% [section:features]
# ---------------------------------------------------------------------------
# Hand-shape features: rotation-, scale-, translation- and mirror-invariant
# ---------------------------------------------------------------------------
FINGER_CHAINS = {"thumb": [0, 1, 2, 3, 4], "index": [0, 5, 6, 7, 8],
                 "middle": [0, 9, 10, 11, 12], "ring": [0, 13, 14, 15, 16],
                 "pinky": [0, 17, 18, 19, 20]}


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def hand_features(world: np.ndarray) -> Dict[str, float]:
    """Engineered features from MediaPipe's metric 3D (world) landmarks.

    Joint bend angles and length ratios do not change when the hand is rotated,
    moved, scaled or mirrored, so a single classifier serves upright (own) and
    upside-down (opponent) hands and both left and right hands.
    """
    W = np.asarray(world, dtype=float)
    W = W - W[0]
    palm = np.linalg.norm(W[9] - W[0]) + 1e-9
    centre = W[[0, 5, 9, 13, 17]].mean(axis=0)
    f = {}
    for name, ch in FINGER_CHAINS.items():
        for k, joint in zip((1, 2, 3), ("base", "mid", "end")):
            f[f"{name}_bend_{joint}"] = _angle_deg(W[ch[k]] - W[ch[k - 1]], W[ch[k + 1]] - W[ch[k]])
        f[f"{name}_ext_ratio"] = np.linalg.norm(W[ch[4]] - W[0]) / (np.linalg.norm(W[ch[1]] - W[0]) + 1e-9)
        f[f"{name}_tip_to_palm"] = np.linalg.norm(W[ch[4]] - centre) / palm
    f["spread_index_middle"] = _angle_deg(W[8] - W[5], W[12] - W[9])
    f["spread_middle_ring"] = _angle_deg(W[12] - W[9], W[16] - W[13])
    f["tips_index_middle"] = np.linalg.norm(W[8] - W[12]) / palm
    f["tips_thumb_index"] = np.linalg.norm(W[4] - W[8]) / palm
    f["tips_ring_pinky"] = np.linalg.norm(W[16] - W[20]) / palm
    return f


FEATURE_NAMES = list(hand_features(np.random.default_rng(0).normal(size=(21, 3))).keys())


def feature_vector(world: np.ndarray) -> np.ndarray:
    f = hand_features(world)
    return np.array([f[k] for k in FEATURE_NAMES])


def canonical_coordinates(lm: np.ndarray) -> np.ndarray:
    """Alternative feature set: image landmarks translated to the wrist, rotated so the
    wrist->middle-MCP axis points up, scaled to unit palm length and mirrored to a
    common chirality. Returns a flat 63-vector (x, y, z per landmark)."""
    P = np.asarray(lm, dtype=float).copy()
    P -= P[0]
    v = P[9, :2]
    ang = math.atan2(v[0], -v[1])                      # angle from 'up'
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, s], [-s, c]])
    P[:, :2] = P[:, :2] @ R.T
    P /= (np.linalg.norm(P[9, :2]) + 1e-9)
    if P[5, 0] > P[17, 0]:                             # mirror so index is left of pinky
        P[:, 0] *= -1
    return P.reshape(-1)


# %% [section:classifiers]
# ---------------------------------------------------------------------------
# Hand-shape classifiers
# ---------------------------------------------------------------------------
CLASSES = np.array(["R", "P", "S"])


from sklearn.base import BaseEstimator, ClassifierMixin


class RuleBasedClassifier(ClassifierMixin, BaseEstimator):
    """Transparent baseline: a finger is 'extended' when its two distal joints are
    nearly straight. Soft extension scores are compared with three templates:
      Rock = (0,0,0,0), Paper = (1,1,1,1), Scissors = (1,1,0,0)
    for (index, middle, ring, pinky). The thumb is ignored because people place it
    inconsistently. Only the bend threshold is tuned on training data."""

    templates = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]], dtype=float)

    _IDX = [[FEATURE_NAMES.index(f"{n}_bend_mid"), FEATURE_NAMES.index(f"{n}_bend_end")]
            for n in ("index", "middle", "ring", "pinky")]

    def __init__(self, threshold_deg: float = 60.0, softness_deg: float = 12.0, sharpness: float = 4.0):
        self.threshold_deg = threshold_deg
        self.softness_deg = softness_deg
        self.sharpness = sharpness

    def extension(self, X: np.ndarray) -> np.ndarray:
        """Soft 'finger is straight' score in [0, 1] for index, middle, ring, pinky."""
        X = np.asarray(X, dtype=float)
        bend = np.stack([X[:, i].sum(axis=1) for i in self._IDX], axis=1)
        return 1.0 / (1.0 + np.exp((bend - self.threshold_deg) / self.softness_deg))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        E = self.extension(np.atleast_2d(X))
        d = np.abs(E[:, None, :] - self.templates[None]).sum(axis=2)
        z = np.exp(-self.sharpness * (d - d.min(axis=1, keepdims=True)))
        return z / z.sum(axis=1, keepdims=True)

    def predict(self, X):
        return CLASSES[np.argmax(self.predict_proba(X), axis=1)]

    def fit(self, X, y):
        """Tune the single bend threshold by grid search on the training data."""
        self.classes_ = CLASSES.copy()
        grid = np.arange(30, 121, 5)
        accs = []
        for t in grid:
            self.threshold_deg = float(t)
            accs.append(np.mean(self.predict(X) == np.asarray(y)))
        self.threshold_deg = float(grid[int(np.argmax(accs))])
        self.fit_curve_ = (grid, np.array(accs))
        return self


class ShapeClassifier:
    """Wraps a fitted scikit-learn model (or the rule-based model) and adds a
    reject option: predictions with max probability below `reject_below` are
    flagged as uncertain."""

    def __init__(self, model, name: str, reject_below: float = 0.55):
        self.model = model
        self.name = name
        self.reject_below = reject_below

    def classify(self, world: np.ndarray) -> Tuple[str, np.ndarray, bool]:
        p = self.model.predict_proba(feature_vector(world)[None])[0]
        # scikit-learn orders columns by sorted class label; map to R, P, S order
        if hasattr(self.model, "classes_"):
            order = [list(self.model.classes_).index(c) for c in CLASSES]
            p = p[order]
        k = int(np.argmax(p))
        return CLASSES[k], p, bool(p[k] >= self.reject_below)


# %% [section:system]
# ---------------------------------------------------------------------------
# End-to-end system: image -> game state -> recommendation; winner judging
# ---------------------------------------------------------------------------
@dataclass
class SceneAnalysis:
    hands: List[HandObservation]
    assignment: Dict[str, object]
    valid: bool
    message: str
    self_shapes: Optional[Tuple[str, str]] = None   # (player's LEFT, player's RIGHT)
    opp_shapes: Optional[Tuple[str, str]] = None    # (image-left, image-right)
    timings_ms: Dict[str, float] = field(default_factory=dict)

    def labels_by_slot(self) -> Dict[str, str]:
        """Shapes keyed by image slot, matching the expected-label CSV columns."""
        out = {}
        for h in self.hands:
            if h.player in ("self", "opp") and h.image_side in ("left", "right"):
                out[f"{h.player}_{h.image_side}"] = h.shape
        return out


class RPS1System:
    def __init__(self, detector: HandDetector, classifier: ShapeClassifier,
                 assignment_method: str = "orientation", seed: Optional[int] = None):
        self.detector = detector
        self.classifier = classifier
        self.assignment_method = assignment_method
        self.rng = np.random.default_rng(seed)

    def analyze(self, rgb: np.ndarray, expected_hands: int = 4) -> SceneAnalysis:
        t0 = time.perf_counter()
        hands = self.detector.detect(rgb)
        t1 = time.perf_counter()
        info = assign_players(hands, self.assignment_method, image_height=rgb.shape[0])
        t2 = time.perf_counter()
        for h in hands:
            h.shape, h.shape_probs, sure = self.classifier.classify(h.world)
            h.confidence = float(h.shape_probs.max())
        t3 = time.perf_counter()
        timings = {"detect": 1e3 * (t1 - t0), "assign": 1e3 * (t2 - t1), "classify": 1e3 * (t3 - t2)}
        if len(hands) != expected_hands:
            return SceneAnalysis(hands, info, False,
                                 f"Expected {expected_hands} hands but detected {len(hands)}.", timings_ms=timings)
        msgs = []
        if not info.get("orientation_consistent", False):
            msgs.append("orientation rule is ambiguous (check camera setup)")
        if not info.get("methods_agree", False):
            msgs.append("orientation and position rules disagree")
        low = [h for h in hands if h.confidence < self.classifier.reject_below]
        if low:
            msgs.append(f"{len(low)} low-confidence shape(s)")
        if expected_hands == 4:
            me = {h.physical_side: h.shape for h in hands if h.player == "self"}
            op = {h.image_side: h.shape for h in hands if h.player == "opp"}
            self_shapes = (me.get("left"), me.get("right"))
            opp_shapes = (op.get("left"), op.get("right"))
        else:
            self_shapes = opp_shapes = None
        return SceneAnalysis(hands, info, True, "; ".join(msgs) if msgs else "OK",
                             self_shapes, opp_shapes, timings)

    def recommend(self, scene: SceneAnalysis) -> Optional[Recommendation]:
        if not scene.valid or None in scene.self_shapes or None in scene.opp_shapes:
            return None
        t0 = time.perf_counter()
        rec = recommend(scene.self_shapes, scene.opp_shapes, self.rng)
        scene.timings_ms["decide"] = 1e3 * (time.perf_counter() - t0)
        return rec

    def judge(self, rgb: np.ndarray) -> Dict[str, object]:
        """Stage-2 referee: one remaining hand per player -> winner."""
        scene = self.analyze(rgb, expected_hands=2)
        if not scene.valid:
            return {"valid": False, "message": scene.message, "scene": scene}
        me = [h for h in scene.hands if h.player == "self"][0]
        op = [h for h in scene.hands if h.player == "opp"][0]
        score = rps_payoff(me.shape, op.shape)
        verdict = {1: "You win", 0: "Tie (replay)", -1: "Opponent wins"}[score]
        return {"valid": True, "self": me.shape, "opp": op.shape, "payoff": score,
                "verdict": verdict, "scene": scene}


def load_rgb(path) -> np.ndarray:
    """Load an image file as an RGB uint8 array, honouring EXIF orientation
    (phone photos are often stored sideways with an EXIF rotation flag)."""
    from PIL import ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    # Very large phone photos are downscaled: landmarks do not need 12 MP.
    if max(im.size) > 1600:
        im.thumbnail((1600, 1600))
    return np.asarray(im)


# %% [section:capture]
# ---------------------------------------------------------------------------
# Webcam capture (OpenCV)
# ---------------------------------------------------------------------------
class WebcamCapture:
    """Minimal webcam wrapper.

    Usage:
        with WebcamCapture(index=0) as cam:
            rgb = cam.capture()
    A few frames are discarded after opening so auto-exposure can settle.
    """

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, warmup_frames: int = 10):
        self.index, self.width, self.height, self.warmup = index, width, height, warmup_frames
        self.cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.release()

    def open(self):
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {self.index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        for _ in range(self.warmup):
            self.cap.read()

    def capture(self) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def save(self, rgb: np.ndarray, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(path, quality=95)
        return path

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class ColabCamera:
    """Browser webcam for Google Colab, whose cloud machine has no camera of its own.
    capture() shows a live preview with a Capture button in the cell output."""

    JS = """
    async function takePhoto(w, h, quality) {
      const div = document.createElement('div');
      const btn = document.createElement('button');
      btn.textContent = 'Capture';
      const video = document.createElement('video');
      video.style.display = 'block';
      const stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: w}, height: {ideal: h}}});
      div.appendChild(btn); div.appendChild(video); document.body.appendChild(div);
      video.srcObject = stream;
      await video.play();
      google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
      await new Promise((resolve) => btn.onclick = resolve);
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth; canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      stream.getVideoTracks()[0].stop();
      div.remove();
      return canvas.toDataURL('image/jpeg', quality);
    }"""

    def __init__(self, width: int = 1280, height: int = 720):
        self.width, self.height = width, height

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def capture(self) -> np.ndarray:
        import base64, io
        from IPython.display import display, Javascript
        from google.colab.output import eval_js
        display(Javascript(self.JS))
        data = eval_js(f"takePhoto({self.width}, {self.height}, 0.92)")
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(data.split(",")[1]))).convert("RGB"))

    save = WebcamCapture.save


# %% [section:display]
# ---------------------------------------------------------------------------
# Display of the analysis and the recommendation
# ---------------------------------------------------------------------------
_OUTLINE = [patheffects.withStroke(linewidth=3, foreground="white")]


def draw_scene(ax, rgb: np.ndarray, scene: SceneAnalysis, rec: Optional[Recommendation] = None,
               show_landmarks: bool = True, hide_choice: bool = False):
    ax.imshow(rgb)
    ax.axis("off")
    for h in scene.hands:
        x0, y0, x1, y1 = h.bbox
        pad = 0.08 * max(x1 - x0, y1 - y0)
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        style, lw = "-", 2.0
        if rec is not None and not hide_choice and h.player == "self":
            keep_side = ["left", "right"][rec.keep_index]
            if h.physical_side == keep_side:
                lw = 4.5
            else:
                style = "--"
                ax.plot([x0, x1], [y0, y1], color="black", lw=2.5)
                ax.plot([x0, x1], [y1, y0], color="black", lw=2.5)
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="black",
                                   lw=lw, ls=style, path_effects=_OUTLINE))
        if show_landmarks:
            for a, b in HAND_CONNECTIONS:
                ax.plot(h.lm[[a, b], 0], h.lm[[a, b], 1], color="white", lw=1.0, alpha=0.9)
            ax.scatter(h.lm[:, 0], h.lm[:, 1], s=6, c="black", zorder=3)
        who = "YOU" if h.player == "self" else "OPP"
        side = h.physical_side.upper() if h.player == "self" else f"their {h.physical_side.upper()}"
        txt = f"{who} {side}\n{SHAPE_NAMES.get(h.shape, '?')} ({h.confidence:.2f})"
        ty = y0 - 6 if h.player == "self" else y1 + 6
        va = "bottom" if h.player == "self" else "top"
        ax.text(0.5 * (x0 + x1), ty, txt, ha="center", va=va, fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="black", lw=1))


def show_recommendation(rgb: np.ndarray, scene: SceneAnalysis, rec: Optional[Recommendation],
                        hide_choice: bool = False, save_path=None):
    """Two-panel display: annotated photo (left) and payoff matrix, optimal
    probabilities and the sampled recommendation (right).
    hide_choice=True shows only the probabilities (which are not secret in an
    equilibrium) and keeps the sampled action private."""
    fig = plt.figure(figsize=(12, 5.2))
    ax_img = fig.add_axes([0.01, 0.02, 0.55, 0.96])
    draw_scene(ax_img, rgb, scene, rec, hide_choice=hide_choice)
    ax = fig.add_axes([0.62, 0.42, 0.34, 0.48])
    if rec is None:
        ax.axis("off")
        ax.text(0, 0.5, "No recommendation:\n" + scene.message, fontsize=12, va="center")
    else:
        sol = rec.solution
        labels = [f"keep LEFT\n({SHAPE_NAMES[rec.my_hands[0]]})", f"keep RIGHT\n({SHAPE_NAMES[rec.my_hands[1]]})"]
        bw_bar(ax, [0, 1], rec.hand_probs, i=1, width=0.55)
        for k, p in enumerate(rec.hand_probs):
            ax.text(k, p + 0.03, f"{p:.3f}", ha="center", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.15); ax.set_ylabel("probability of keeping")
        ax.set_title(f"You {''.join(rec.my_hands)} vs opponent {''.join(rec.opp_hands)}   "
                     f"value = {rec.value:+.3f}")
        head = "you \\ opp  " + "".join(f"{SHAPE_NAMES[c]:>10}" for c in sol.cols)
        body = "\n".join(f"{SHAPE_NAMES[r]:<11}" + "".join(f"{v:>+10.0f}" for v in sol.A[i])
                         for i, r in enumerate(sol.rows))
        fig.text(0.62, 0.31, "Your payoff matrix\n" + head + "\n" + body, family="DejaVu Sans Mono",
                 fontsize=9, va="top")
        msg = "Recommendation hidden (private mode)" if hide_choice else rec.describe()
        fig.text(0.62, 0.06, msg, fontsize=12, weight="bold",
                 bbox=dict(boxstyle="round", fc="white", ec="black", lw=2))
    if scene.message != "OK":
        fig.text(0.62, 0.95, "Warning: " + scene.message, fontsize=9)
    if save_path:
        fig.savefig(save_path, dpi=110, bbox_inches="tight")
    return fig


# %% [section:dataset]
# ---------------------------------------------------------------------------
# Dataset utilities: single-hand landmark extraction for classifier training
# ---------------------------------------------------------------------------
def rotate_rgb(rgb: np.ndarray, quarter_turns: int) -> np.ndarray:
    """Rotate counter-clockwise by 90 degrees x quarter_turns.
    In the DrGFreeman images fingers point left, so 1 -> fingers down (opponent
    orientation), 3 -> fingers up (own orientation)."""
    return np.ascontiguousarray(np.rot90(rgb, quarter_turns))


def make_single_landmarker(model_path: Path = HAND_MODEL_PATH, min_conf: float = 0.3):
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf)
    with quiet_native_stderr():
        return mp_vision.HandLandmarker.create_from_options(opts)


def extract_landmark_table(files: Sequence[Path], labels: Sequence[str],
                           rotations: Sequence[int] = (0, 1, 2, 3),
                           model_path: Path = HAND_MODEL_PATH) -> Dict[str, np.ndarray]:
    """Run the landmarker on every (image, rotation) pair.
    Returns arrays: file index, rotation, label, detected flag, image landmarks,
    world landmarks and handedness."""
    lmk = make_single_landmarker(model_path)
    rec = {k: [] for k in ("idx", "rot", "label", "detected", "lm", "world", "handedness", "hscore")}
    for i, (f, y) in enumerate(zip(files, labels)):
        base = load_rgb(f)
        for q in rotations:
            rgb = rotate_rgb(base, q)
            h, w = rgb.shape[:2]
            with quiet_native_stderr():
                res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            ok = len(res.hand_landmarks) > 0
            lm = np.array([[p.x * w, p.y * h, p.z * w] for p in res.hand_landmarks[0]]) if ok else np.full((21, 3), np.nan)
            wl = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]]) if ok else np.full((21, 3), np.nan)
            rec["idx"].append(i); rec["rot"].append(q); rec["label"].append(y); rec["detected"].append(ok)
            rec["lm"].append(lm); rec["world"].append(wl)
            rec["handedness"].append(res.handedness[0][0].category_name if ok else "")
            rec["hscore"].append(float(res.handedness[0][0].score) if ok else np.nan)
    lmk.close()
    return {k: np.array(v) for k, v in rec.items()}


# %% [section:benchmark]
# ---------------------------------------------------------------------------
# Synthetic four-hand scenes for controlled robustness testing
# ---------------------------------------------------------------------------
def chroma_key_mask(rgb: np.ndarray) -> np.ndarray:
    """Soft foreground mask (hand + forearm) for a green-screen image.
    Green pixels (hue 35-95 on OpenCV's 0-180 scale, enough saturation) are
    background. The largest connected component is kept (removes stand parts)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 35) & (h <= 95) & (s >= 50) & (v >= 25)
    fg = (~green).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        fg = (lab == k).astype(np.uint8)
    soft = cv2.GaussianBlur(fg.astype(np.float32), (5, 5), 1.2)
    return np.clip(soft, 0, 1)


def despill(rgb: np.ndarray) -> np.ndarray:
    """Remove green fringe on the hand outline: G is limited to max(R, B)."""
    out = rgb.astype(np.int16).copy()
    out[..., 1] = np.minimum(out[..., 1], np.maximum(out[..., 0], out[..., 2]) + 8)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_background(kind: str, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "green":
        base = np.array([40, 150, 70], np.float32) * (0.9 + 0.2 * rng.random())
        img = np.broadcast_to(base, (H, W, 3)).copy()
    elif kind == "gray":
        g = 150 + 40 * (xx / W - 0.5) + 20 * (yy / H - 0.5)
        img = np.stack([g, g, g * 1.02], axis=-1)
    elif kind == "table":                                   # procedural wood grain
        phase = rng.uniform(0, 6.28)
        warp = 9 * np.sin(xx / 160 + phase) + 2 * np.sin(xx / 37)
        grain = 0.5 + 0.5 * np.sin((yy + warp) / 9.0 + 0.6 * np.sin(yy / 53))
        base = np.array([150, 105, 65], np.float32) * rng.uniform(0.85, 1.1)
        img = base * (0.92 + 0.12 * grain[..., None])
    elif kind == "dark":
        img = np.full((H, W, 3), 35, np.float32)
    elif kind == "clutter":                                 # random shapes, then blur
        img = np.full((H, W, 3), 200, np.float32)
        canvas = img.astype(np.uint8).copy()
        for _ in range(40):
            c = tuple(int(v) for v in rng.integers(0, 255, 3))
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            if rng.random() < 0.5:
                cv2.rectangle(canvas, (x, y), (x + int(rng.integers(20, 200)), y + int(rng.integers(20, 120))), c, -1)
            else:
                cv2.circle(canvas, (x, y), int(rng.integers(10, 70)), c, -1)
        img = cv2.GaussianBlur(canvas, (0, 0), 2.0).astype(np.float32)
    else:
        raise ValueError(kind)
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@dataclass
class SceneSpec:
    background: str = "mixed"     # green / gray / table / dark / clutter / mixed
    rot_jitter: float = 15.0      # max |extra in-plane rotation| per hand, degrees
    rot_fixed: Optional[float] = None   # if set, every hand is rotated by +/- this angle
    hand_scale: float = 1.0       # relative hand size (1.0 = hand ~half image height)
    brightness: Tuple[float, float] = (0.8, 1.2)
    blur_sigma: float = 0.0
    noise_std: float = 2.0
    jpeg_quality: int = 90
    W: int = 960
    H: int = 720


BACKGROUNDS = ["green", "gray", "table", "dark", "clutter"]


def generate_scene(hand_pool: Dict[str, List[Path]], spec: SceneSpec, rng: np.random.Generator,
                   labels: Optional[Sequence[str]] = None):
    """Compose one Stage-1 photo: two upright own hands (bottom) and two upside-down
    opponent hands (top). labels = (self_left, self_right, opp_left, opp_right)
    by image position; random if None. Returns (rgb, ground_truth list)."""
    W, H = spec.W, spec.H
    kind = spec.background if spec.background != "mixed" else BACKGROUNDS[int(rng.integers(len(BACKGROUNDS)))]
    canvas = make_background(kind, W, H, rng).astype(np.float32)
    if labels is None:
        labels = [SHAPES[int(rng.integers(3))] for _ in range(4)]
    slots = [("self", "left", 0.27), ("self", "right", 0.70), ("opp", "left", 0.30), ("opp", "right", 0.73)]
    gts = []
    for (player, side, cx), lab in zip(slots, labels):
        f = hand_pool[lab][int(rng.integers(len(hand_pool[lab])))]
        tile = np.asarray(Image.open(f).convert("RGB"))
        alpha = chroma_key_mask(tile)
        tile = despill(tile)
        q = 3 if player == "self" else 1                  # fingers up / fingers down
        tile, alpha = rotate_rgb(tile, q), np.ascontiguousarray(np.rot90(alpha, q))
        if spec.rot_fixed is not None:
            ang = spec.rot_fixed * (1 if rng.random() < 0.5 else -1)
        else:
            ang = rng.uniform(-spec.rot_jitter, spec.rot_jitter)
        s = spec.hand_scale * (0.5 * H / tile.shape[0]) * rng.uniform(0.9, 1.1)
        tw, th = int(tile.shape[1] * s), int(tile.shape[0] * s)
        rgba = np.dstack([tile, (alpha * 255).astype(np.uint8)])
        im = Image.fromarray(rgba, "RGBA").resize((tw, th), Image.BILINEAR).rotate(ang, Image.BILINEAR, expand=True)
        arr = np.asarray(im).astype(np.float32)
        a = arr[..., 3:] / 255.0
        ph, pw = arr.shape[:2]
        x0 = int(cx * W + rng.uniform(-0.03, 0.03) * W - pw / 2)
        y0 = (H - ph + int(0.04 * ph)) if player == "self" else -int(0.04 * ph)
        # paste with clipping
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(W, x0 + pw), min(H, y0 + ph)
        sub = arr[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        sa = a[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        canvas[cy0:cy1, cx0:cx1] = sa * sub[..., :3] + (1 - sa) * canvas[cy0:cy1, cx0:cx1]
        full_mask = np.zeros((H, W), np.float32)
        full_mask[cy0:cy1, cx0:cx1] = sa[..., 0]
        gts.append({"player": player, "side": side, "shape": lab, "mask": full_mask > 0.5,
                    "angle": ang, "source": f.name})
    # photometric perturbations
    b = rng.uniform(*spec.brightness) if isinstance(spec.brightness, tuple) else spec.brightness
    canvas = canvas * b
    if spec.blur_sigma > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), spec.blur_sigma)
    # noise is always drawn (even when std = 0) so every level of a sweep consumes
    # the same random numbers and the scenes stay paired across levels
    canvas = canvas + spec.noise_std * rng.normal(0, 1, canvas.shape)
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if spec.jpeg_quality < 100:
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, spec.jpeg_quality])
        out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out, gts, kind


def match_detections(hands: List[HandObservation], gts: List[dict]) -> Dict[str, object]:
    """Match each detection to the ground-truth hand whose mask contains its palm
    centre. Unmatched or duplicate detections count as false positives."""
    H, W = gts[0]["mask"].shape
    matched = {}
    fp = 0
    for h in hands:
        x, y = np.clip(h.palm_centre.round().astype(int), [0, 0], [W - 1, H - 1])
        hits = [k for k, g in enumerate(gts) if g["mask"][y, x]]
        if not hits:
            fp += 1
            continue
        k = hits[0]
        if k in matched:
            fp += 1
        else:
            matched[k] = h
    return {"matched": matched, "fp": fp, "fn": len(gts) - len(matched)}


def evaluate_scene(system: "RPS1System", rgb: np.ndarray, gts: List[dict]) -> Dict[str, object]:
    t0 = time.perf_counter()
    scene = system.analyze(rgb)
    total_ms = 1e3 * (time.perf_counter() - t0)
    m = match_detections(scene.hands, gts)
    row = {"n_det": len(scene.hands), "tp": len(m["matched"]), "fp": m["fp"], "fn": m["fn"],
           "assign_ok": 0, "shape_ok": 0, "slot_ok": 0, "ms": total_ms, "valid": scene.valid}
    per_hand = []
    for k, g in enumerate(gts):
        h = m["matched"].get(k)
        rec = {"gt_player": g["player"], "gt_shape": g["shape"], "gt_side": g["side"], "angle": g["angle"],
               "detected": h is not None}
        if h is not None:
            rec.update({"pred_player": h.player, "pred_shape": h.shape, "pred_side": h.image_side,
                        "upness": h.upness, "handedness": h.handedness, "conf": h.confidence, "source": h.source,
                        "palm_y_frac": float(h.palm_centre[1] / rgb.shape[0])})
            row["assign_ok"] += h.player == g["player"]
            row["shape_ok"] += h.shape == g["shape"]
            row["slot_ok"] += (h.player == g["player"]) and (h.image_side == g["side"])
        per_hand.append(rec)
    row["scene_ok"] = bool(row["tp"] == 4 and row["fp"] == 0 and row["assign_ok"] == 4
                           and row["shape_ok"] == 4 and row["slot_ok"] == 4)
    return {"row": row, "hands": per_hand, "scene": scene}


def run_benchmark(system, hand_pool, spec: SceneSpec, n_scenes: int, seed: int):
    rng = np.random.default_rng(seed)
    rows, hands = [], []
    for i in range(n_scenes):
        rgb, gts, kind = generate_scene(hand_pool, spec, rng)
        r = evaluate_scene(system, rgb, gts)
        r["row"]["background"] = kind
        r["row"]["scene_id"] = i
        rows.append(r["row"])
        for h in r["hands"]:
            h["scene_id"] = i; h["background"] = kind
            hands.append(h)
    return pd.DataFrame(rows), pd.DataFrame(hands)


def regenerate_scene(hand_pool, spec: SceneSpec, seed: int, scene_id: int):
    """Re-create scene number scene_id of run_benchmark(..., seed) exactly."""
    rng = np.random.default_rng(seed)
    for i in range(scene_id + 1):
        out = generate_scene(hand_pool, spec, rng)
    return out


def summarise_benchmark(df: pd.DataFrame, dh: pd.DataFrame) -> Dict[str, Tuple[float, float, float]]:
    """Headline metrics with 95 % Wilson intervals."""
    det = dh["detected"]
    tp, fp = int(df["tp"].sum()), int(df["fp"].sum())
    d = dh[det]
    return {
        "detection recall": wilson_ci(int(det.sum()), len(dh)),
        "detection precision": wilson_ci(tp, tp + fp),
        "assignment accuracy": wilson_ci(int((d["pred_player"] == d["gt_player"]).sum()), len(d)),
        "shape accuracy": wilson_ci(int((d["pred_shape"] == d["gt_shape"]).sum()), len(d)),
        "scene fully correct": wilson_ci(int(df["scene_ok"].sum()), len(df)),
    }
