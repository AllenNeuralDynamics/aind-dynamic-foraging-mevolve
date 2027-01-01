"""One cohort's teacher targets as padded arrays, and the mouse slices the workers get.

    python -m mevolve.distill.payload --targets <dir of <mouse>.npz> --mice mice.json --out <dir>

With ``--choices`` the factual targets are the mouse's own choices instead of the teacher's probabilities, and the
branches are left out of the score (``levels`` in ``meta.json``): the control search, scored like a likelihood.
With ``--blind`` as well, nothing of the teacher is written (``blind`` in ``meta.json``): the prompt and the feedback
then name no network and leave out what a comparison with one had taught us.

Per mouse, up to ``--sessions`` fit sessions and as many score sessions, spread evenly over its training,
each cut at ``--trials`` trials (ignored trials included). Arrays: ``outcome`` (M, 2, S, T; -1 = padding),
``factual`` (M, 2, S, T, 3), ``one_step`` (..., 5, 3), ``two_step`` (..., 25, 3), log-probabilities in float32;
axis 1 is 0 = fit, 1 = score. ``meta.json`` holds the mice and the sha256 of every array.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROLES = ("tuned", "scored")
LEVELS = ("factual", "one_step", "two_step")
WIDTH = {"factual": (3,), "one_step": (5, 3), "two_step": (25, 3)}


def spread(idx: np.ndarray, k: int) -> np.ndarray:
    return idx if len(idx) <= k else idx[np.unique(np.linspace(0, len(idx) - 1, k).round().astype(int))]


CERTAIN = -30.0       # log-probability of a response that did not happen, when the target is the mouse's choice


def own_choices(outcome: np.ndarray) -> np.ndarray:
    """The mouse's responses as log-probabilities: 0 for what it did, ``CERTAIN`` for the other two."""
    response = np.where(outcome == 4, 2, np.maximum(outcome, 0) // 2)
    return np.where(np.arange(3) == response[..., None], 0.0, CERTAIN).astype(np.float32)


def build(targets: Path, mice: list[str], out: Path, sessions: int, trials: int, choices: bool = False, blind: bool = False) -> dict:
    M = len(mice)
    A = {"outcome": np.full((M, 2, sessions, trials), -1, np.int8),
         **{l: np.zeros((M, 2, sessions, trials, *WIDTH[l]), np.float32) for l in LEVELS}}
    ids, cut = {}, 0
    for m, mouse in enumerate(mice):
        z = np.load(targets / f"{mouse}.npz")
        bounds, role = z["bounds"], z["role"]
        arrays = {k: z[k] for k in ("outcome", *LEVELS)}
        ids[mouse] = {}
        for r, name in enumerate(ROLES):
            keep = spread(np.flatnonzero(role == name), sessions)
            ids[mouse][name] = [str(z["session_ids"][i]) for i in keep]
            for j, s in enumerate(keep):
                n = min(int(bounds[s + 1] - bounds[s]), trials)
                cut += int(bounds[s + 1] - bounds[s]) - n
                for k, a in arrays.items():
                    A[k][m, r, j, :n] = a[bounds[s]:bounds[s] + n]
    out.mkdir(parents=True, exist_ok=True)
    if blind and not choices:
        raise ValueError("a blind payload needs the mice's own choices as its target")
    teacher = A["factual"]
    if choices:
        A["factual"] = own_choices(A["outcome"])
        if blind:
            A["one_step"][:], A["two_step"][:] = 0, 0       # no teacher, no branches
        else:
            A["teacher"] = teacher
    levels = ("factual",) if choices else LEVELS
    ref = reference(A)
    digests = {}
    for k, a in A.items():
        np.save(out / f"{k}.npy", a)
        digests[k] = hashlib.sha256((out / f"{k}.npy").read_bytes()).hexdigest()
    meta = {"mice": mice, "sessions": ids, "max_sessions": sessions, "max_trials": trials, "trials_cut": cut,
            "n_trials": int((A["outcome"] >= 0).sum()), "ignored_share": float((A["outcome"] == 4).sum() / (A["outcome"] >= 0).sum()),
            "levels": levels, **({"blind": True} if blind else {}), "ref": ref, "sha256": digests}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def reference(A: dict) -> dict:
    """Per level, the KL (nats per prediction) of a constant prediction: each mouse's mean teacher distribution."""
    out = {}
    real = A["outcome"] >= 0
    taken = A["outcome"][..., None] == np.arange(5)
    w = {"factual": real * 1.0, "one_step": (real[..., None] & ~taken) * 1.0}
    w["two_step"] = np.repeat(w["one_step"], 5, axis=-1)
    for l in LEVELS:
        total, count = 0.0, 0.0
        for m in range(len(real)):
            t, wm = A[l][m].astype(float), w[l][m]
            mean = (np.exp(t) * wm[..., None]).reshape(-1, 3).sum(0) / max(wm.sum(), 1)
            total += float((wm * (np.exp(t) * (t - np.log(mean))).sum(-1)).sum())
            count += float(wm.sum())
        out[l] = total / count
    return out


class Payload:
    """A built payload, memory-mapped; ``mouse(m)`` copies one mouse's arrays for a worker."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.levels = tuple(self.meta.get("levels", LEVELS))
        self.blind = self.meta.get("blind", False)
        extra = ("teacher",) if (self.path / "teacher.npy").exists() else ()
        self.arrays = {k: np.load(self.path / f"{k}.npy", mmap_mode="r") for k in ("outcome", *LEVELS, *extra)}
        self.mice = self.meta["mice"]

    def mouse(self, m: int) -> dict:
        return {"mouse": self.mice[m], **{k: np.array(a[m]) for k, a in self.arrays.items()}}

    def pooled(self, n_mice: int, per_mouse: int) -> dict:
        """Fit sessions of ``n_mice`` evenly spaced mice, ``per_mouse`` each, as one pseudo-mouse."""
        ms = np.unique(np.linspace(0, len(self.mice) - 1, n_mice).round().astype(int))
        parts = {k: [] for k in self.arrays}
        for m in ms:
            real = np.flatnonzero((self.arrays["outcome"][m, 0] >= 0).any(1))
            for s in spread(real, per_mouse):
                for k, a in self.arrays.items():
                    parts[k].append(np.array(a[m, 0, s]))
        n = len(ms) * per_mouse
        out = {}
        for k, v in parts.items():
            while len(v) < n:                       # a fixed shape, so every worker compiles once
                v.append(np.full_like(v[0], -1 if k == "outcome" else 0))
            out[k] = np.stack(v)
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--mice", type=Path, required=True, help="JSON list of subject ids")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--trials", type=int, default=768)
    ap.add_argument("--choices", action="store_true", help="the mice's own choices as the target (control search)")
    ap.add_argument("--blind", action="store_true", help="with --choices: write nothing of the teacher")
    a = ap.parse_args()
    meta = build(a.targets, json.loads(a.mice.read_text()), a.out, a.sessions, a.trials, a.choices, a.blind)
    print(json.dumps({k: meta[k] for k in ("n_trials", "trials_cut", "ignored_share", "ref")}))


if __name__ == "__main__":
    main()
