"""Fit and score one program on two cohorts: validation mice give the score, generation mice the feedback.

``combined_score`` = 100 x the teacher's predictions explained: 1 minus the program's KL from the teacher over a
constant prediction's, averaged over the three levels, on the validation mice's score sessions. 100 is the teacher
itself, 0 a constant. The mice's own choices are scored too (private: Claude never sees them).
"""
from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from mevolve.evaluate import _die_with_parent, from_json, json_call
from mevolve.workers import WORKER_ENV

LEVELS = ("factual", "one_step", "two_step")


def _load(program_path: str):
    from mevolve import isolation

    if mp.parent_process() is not None:
        isolation.install(program_path)
    return _cached_program(program_path)


_PROGRAMS: dict = {}


def _cached_program(path: str):
    from mevolve.distill import program

    if path not in _PROGRAMS:
        _PROGRAMS[path] = program.load(path)
    return _PROGRAMS[path]


def _warm_imports() -> None:
    """Pool initializer: everything a fit imports lazily, before isolation starts."""
    _die_with_parent()
    import scipy.optimize  # noqa: F401
    from mevolve.distill import fit  # noqa: F401


def _inspect(path: str, shape: dict) -> dict:
    from mevolve.distill import program
    from mevolve.search.checks import ProgramRejected

    prog = _load(path)
    if (len(prog.params), prog.n_latent) != (shape["n_params"], shape["n_latent"]):
        raise ProgramRejected("the loaded program differs from what its literals declare")
    program.check_shapes(prog)
    return {k: list(v) for k, v in prog.params.items()}


def _start(path: str, d: dict, ref: list, seed: int) -> list:
    from mevolve.distill import fit

    import jax.numpy as jnp

    d = {k: jnp.asarray(v) for k, v in d.items()}
    return list(fit.pooled_start(_load(path), d, ref, seed))


def _mouse(path: str, d: dict, starts: list, ref: list, maxiter: int = 80) -> dict:
    from mevolve.distill import fit

    t0 = time.time()
    r = fit.fit_mouse(_load(path), d, starts, ref, maxiter)
    return {**r, "seconds": time.time() - t0}


@contextlib.contextmanager
def _worker_env():
    """One single-threaded CPU JAX process per worker; spawned workers read these at start."""
    env = {**WORKER_ENV, "JAX_PLATFORMS": "cpu"}
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def run(program_path: Path, generation: Path, validation: Path, workers: int, shape: dict | None = None,
        n_starts: int = 24, keep: int = 3, maxiter: int = 600) -> dict:
    """Records per mouse for both cohorts, and the pooled starts. ``n_starts``: attempts of the pooled stage, a fixed number so
    that a score does not depend on the CPUs. ``keep``: how many different pooled solutions each mouse
    starts from. ``maxiter`` is a ceiling: most programs converge in 50 steps, some with 25 parameters need 300. One start is not enough: q_learning3 scores 82.2 from its best pooled solution and 86.4 from three."""
    from mevolve.distill.payload import Payload

    path = str(Path(program_path).resolve())
    gen, val = Payload(generation), Payload(validation)
    if gen.levels != val.levels:
        raise ValueError(f"the two payloads score different levels: {gen.levels} and {val.levels}")
    if gen.blind != val.blind:
        raise ValueError("one payload is blind to the teacher and the other is not")
    ref = [gen.meta["ref"][l] for l in gen.levels]
    pooled = gen.pooled(n_mice=16, per_mouse=2)
    t0 = time.time()
    with _worker_env(), mp.get_context("spawn").Pool(workers, initializer=_warm_imports) as pool:
        call = lambda fn, args: pool.apply_async(json_call, (fn, args))      # noqa: E731
        bounds = from_json(call(_inspect, (path, shape)).get()) if shape else None
        starts = [from_json(r.get()) for r in [call(_start, (path, pooled, ref, seed)) for seed in range(n_starts)]]
        starts.sort(key=lambda s: s[1])
        chosen = [starts[0][0]]
        for u, _ in starts[1:]:                 # the next best that is a different solution
            if len(chosen) < keep and np.abs(np.tanh(np.array(u) / 4) - np.tanh(np.array(chosen[0]) / 4)).max() > 0.1:
                chosen.append(u)
        t1 = time.time()
        jobs = [(c, m) for c, p in enumerate((gen, val)) for m in range(len(p.mice))]
        results = [call(_mouse, (path, (gen, val)[c].mouse(m), chosen, ref, maxiter)) for c, m in jobs]
        records = [from_json(r.get()) for r in results]
    k = len(gen.mice)
    return {"generation": records[:k], "validation": records[k:], "bounds": bounds, "pooled_losses": [s[1] for s in starts], "levels": gen.levels, "blind": gen.blind,
            "n_chosen": len(chosen), "seconds": {"pooled": t1 - t0, "mice": time.time() - t1}}


def explained(records: list[dict], levels: tuple = LEVELS) -> dict:
    """1 - KL / constant's KL per level, pooled over mice by predictions, and the mean of ``levels``. When the target is
    the mice's own choices (the control search), the factual level is divided by the teacher's own value, so that 1 is
    the teacher's prediction of the mice; a blind payload has no teacher, and 1 is then every response foreseen."""
    out = {}
    for l in LEVELS:
        a = np.array([r["levels"][l] for r in records])
        if a[:, 2].sum() > 0:           # a blind payload has no branches
            out[l] = float(1 - a[:, 0].sum() / a[:, 2].sum())
    if levels == ("factual",):
        const = sum(r["levels"]["factual"][2] for r in records)
        out["factual"] /= float(1 + sum(r["choice_teacher"]["three"] for r in records) / const)
    out["mean"] = float(np.mean([out[l] for l in levels]))
    return out


def choices(records: list[dict]) -> dict:
    """Per-trial likelihood of the mice's own choices under the program and the teacher."""
    out = {}
    for who, key in (("program", "choice"), ("teacher", "choice_teacher")):
        for kind in ("three", "lr"):
            out[f"{who}_{kind}"] = float(np.exp(sum(r[key][kind] for r in records) / sum(r[key][f"n_{kind}"] for r in records)))
    return out


def _labels(edges: tuple) -> list[str]:
    e = [f"{x:g}" for x in edges]
    return [f"below {e[0]}", *(f"{a} to {b}" for a, b in zip(e, e[1:])), f"above {e[-1]}"]


def shape_lines(records: list[dict]) -> list[str]:
    """The shape of the update: moves by the network's current log-odds, and which history the program's side move misses."""
    from mevolve.distill.fit import ENGAGE_EDGES, FEATURES, SIDE_EDGES, STRENGTH_EDGES

    def total(key):
        return np.sum([np.array(r["detail"]["map"][key]) for r in records], axis=0)

    def row(M, labels):
        return "; ".join(f"{lab}: {t / n:+.2f} -> {g / n:+.2f}" for lab, (n, t, g, _, _) in zip(labels, M) if n > 300)
    lines = ["", "The shape of the update: how far an outcome moves the log-odds, by where the network stands before it",
             "(network -> your program).",
             "Side, toward the chosen side, by the chosen side's log-odds before the lick:"]
    lines += [f"  {k}: {row(total(k), _labels(SIDE_EDGES))}" for k in ("rewarded", "unrewarded")]
    lines += ["Side, on an ignored trial, by the strength of the preference before it:",
              f"  {row(total('ignored'), _labels(STRENGTH_EDGES))}",
              "Engagement (licking vs ignoring), by the engagement log-odds before the outcome:"]
    lines += [f"  {k}: {row(total(f'engagement, {k}'), _labels(ENGAGE_EDGES))}" for k in ("rewarded", "unrewarded", "ignored")]
    lines += ["", "What the program's side move misses (network minus program), regressed on the history before the trial",
              "(effect of one standard deviation, in log-odds; the strongest four):"]
    for k in ("rewarded", "unrewarded"):
        A, b, yy, n = (sum(np.array(r["detail"]["miss"][k][i]) for r in records) for i in range(4))
        sd = np.sqrt(np.maximum(np.diag(A)[1:] / n - (A[0, 1:] / n) ** 2, 1e-12))
        w = np.linalg.solve(A + 1e-6 * n * np.eye(len(A)), b)
        var = yy / n - (b[0] / n) ** 2
        r2 = (float(w @ b) / n - (b[0] / n) ** 2) / max(var, 1e-12)
        top = np.argsort(-np.abs(w[1:] * sd))[:4]
        lines.append(f"  {k} (SD of the miss {np.sqrt(max(var, 0)):.2f}, history explains {100 * max(r2, 0):.0f}% of it): "
                     + "; ".join(f"{FEATURES[i]} {w[1 + i] * sd[i]:+.2f}" for i in top))
    return lines


def pull_lines(records: list[dict]) -> list[str]:
    """Two outcomes in a row: how much a second lick's reward still moves the side, by what the first lick was."""
    from mevolve.distill.fit import STRENGTH_EDGES

    lines = ["", "Two licks in a row. The pull of the second lick's reward: the side log-odds after a rewarded right lick minus those",
             "after a rewarded left lick, by the first lick and by the strength of the preference after it (network -> your program,",
             "each by its own preference):"]
    share = []
    for name in ("rewarded", "unrewarded"):
        T = np.sum([np.array(r["detail"]["pull"][name]["table"]) for r in records], axis=0)     # who, with/against, bin, (n, sum)
        for j, kind in enumerate(("with", "against")):
            cells = "; ".join(f"{lab}: {a[1] / a[0]:.2f} -> {b[1] / b[0]:.2f}" for lab, a, b in zip(_labels(STRENGTH_EDGES), T[0, j], T[1, j]) if min(a[0], b[0]) > 300)
            lines.append(f"  first lick {name}, {kind} the network's old preference: {cells}")
        change = []
        for who in (0, 1):
            A, b, total, n = (sum(np.array(r["detail"]["pull"][name]["slope"][who][i]) for r in records) for i in range(4))
            change.append(100 * np.linalg.solve(A + 1e-6 * np.eye(len(A)), b)[-1] / (total / n))
        share.append(f"{change[0]:+.0f}% -> {change[1]:+.0f}% when it was {name}")
    return lines + ["  At equal preference after it, a first lick that was fully surprising changes the pull of the next reward by",
                    f"  {', '.join(share)}."]


def session_lines(records: list[dict], who: str) -> list[str]:
    """How a mouse's sessions differ, and how much of that the program follows."""
    out = ["", "Sessions of the same mouse differ. Mean prediction in each mouse's lowest and highest third of sessions, ranked by",
           f"the {who} ({who} -> your program), and the share of the session-to-session change your program follows:"]
    for i, name in ((1, "P(repeat last side)"), (3, "P(ignore)")):
        lo, hi, xy = [], [], []
        for r in records:
            S = np.array(r["detail"]["sessions"])
            if len(S) < 6:
                continue
            order = np.argsort(S[:, i])
            k = len(S) // 3
            lo.append(S[order[:k]][:, [i, i + 1]].mean(0))
            hi.append(S[order[-k:]][:, [i, i + 1]].mean(0))
            xy.append(S[:, [i, i + 1]] - S[:, [i, i + 1]].mean(0))
        if not xy:
            continue
        x, y = np.concatenate(xy).T
        (a, b), (c, d) = np.mean(lo, 0), np.mean(hi, 0)
        out.append(f"  {name}: lowest third {a:.3f} -> {b:.3f}, highest third {c:.3f} -> {d:.3f}; followed {100 * (x @ y) / (x @ x):.0f}%")
    return out


def _bins(x: np.ndarray, k: int) -> np.ndarray:
    return np.unique(np.quantile(x, np.linspace(0, 1, k + 1))[1:-1]).searchsorted(x, side="right")


def _by_mouse_r2(A: np.ndarray, y: np.ndarray, fold: np.ndarray) -> float:
    """Share of ``y``'s mean square that a ridge regression on ``A`` predicts in mice it was not fitted on."""
    A = np.c_[np.ones(len(A)), A]
    rest = 0.0
    for k in range(4):
        a, b = fold != k, fold == k
        w = np.linalg.solve(A[a].T @ A[a] + 1e-2 * a.sum() * np.eye(A.shape[1]), A[a].T @ y[a])
        rest += float(((y[b] - A[b] @ w) ** 2).sum())
    return max(0.0, 1 - rest / max(float((y ** 2).sum()), 1e-12))


def error_lines(records: list[dict], who: str, n_pairs: int = 2) -> list[str]:
    """What predicts the errors of the current predictions: how long they last, how much the program's own variables and
    the history could remove, and the pairs of quantities whose combination predicts them best, as 3 x 3 tables."""
    from mevolve.distill.fit import SPANS

    E = [r["detail"]["error"] for r in records]
    names = E[0]["names"]
    R = np.concatenate([np.array(e["rows"], float) for e in E])
    mouse = np.repeat(np.arange(len(E)), [len(e["rows"]) for e in E])
    lag = np.sum([np.array(e["lag"]) for e in E], axis=0)
    n_own = next(i for i, n in enumerate(names) if n.startswith("reward rate"))
    out = ["", f"What predicts the errors of the current predictions ({who} minus your program):"]
    for c, what in enumerate(("P(right, if it licks)", "P(ignore)")):
        ok = ~np.isnan(R[:, c])
        y, X, fold = R[ok, c], R[ok, 2:], mouse[ok] % 4
        if len(y) < 2000 or y.std() < 1e-6:
            continue
        Z = np.clip((X - X.mean(0)) / (X.std(0) + 1e-9), -4, 4)

        def squares(P):
            return np.concatenate([P, *(P[:, i:i + 1] * P[:, i:] for i in range(P.shape[1]))], 1)
        own, every = (_by_mouse_r2(squares(P), y, fold) for P in (Z[:, :n_own], Z))
        r = lag[:, c, 0] / np.sqrt(np.maximum(lag[:, c, 1] * lag[:, c, 2], 1e-12))
        out.append(f"{what}: SD of the error {y.std():.3f}; its correlation with itself " + ", ".join(
            f"{a:.2f} after {k} trials" for a, k in zip(r, SPANS)) + ".")
        out.append(f"  In new mice, a quadratic function of your own variables would remove {100 * own:.0f}% of the squared error; "
                   f"with the history of the session as well, {100 * every:.0f}%.")
        B = [_bins(x, 6) for x in X.T]
        n_b = [int(b.max()) + 1 for b in B]

        def table(i, j, a, b, y):
            cell = a * (int(b.max()) + 1) + b
            n = np.bincount(cell, minlength=(int(a.max()) + 1) * (int(b.max()) + 1))
            return cell, n, np.bincount(cell, y, len(n)) / np.maximum(n, 1)
        rest, used = y.copy(), set()
        for _ in range(n_pairs):
            best = (-1.0, 0, 1)
            for i in range(len(B)):
                for j in range(i + 1, len(B)):
                    if (i, j) in used or n_b[i] < 2 or n_b[j] < 2:
                        continue
                    _, n, m = table(i, j, B[i], B[j], rest)
                    gain = float((n * m * m).sum()) - rest.var() * len(n)       # less what chance gives this many cells
                    best = max(best, (gain, i, j))
            gain, i, j = best
            if gain < 0.01 * float((y ** 2).sum()):
                break
            used.add((i, j))
            three = [np.quantile(X[:, k], [0, 1 / 3, 2 / 3, 1]) for k in (i, j)]
            a, b = (np.clip(q[1:-1].searchsorted(X[:, k], side="right"), 0, 2) for q, k in zip(three, (i, j)))
            out.append(f"  {names[i]} (rows) with {names[j]} (columns): together they remove {100 * gain / float((y ** 2).sum()):.0f}%. Mean error:")
            out.append("    " + " " * 20 + "".join(f"{f'{three[1][k]:.2g} to {three[1][k + 1]:.2g}':>18s}" for k in range(3)))
            for k in range(3):
                cells = [rest[(a == k) & (b == m)] for m in range(3)]
                out.append(f"    {f'{three[0][k]:.2g} to {three[0][k + 1]:.2g}':>20s}" + "".join(
                    f"{v.mean():+18.3f}" if len(v) > 100 else f"{'-':>18s}" for v in cells))
            cell, _, m = table(i, j, B[i], B[j], rest)
            rest = rest - m[cell]
    return out if len(out) > 2 else []


def feedback(val: dict, gen: dict, records: list[dict], bounds: dict | None, levels: tuple = LEVELS, blind: bool = False) -> str:
    """What Claude reads: the score by level, how each outcome moves the teacher and the program, where the
    predictions differ, and the fitted parameters. All details come from the generation mice. ``blind``: no network is
    named, and the tables that a comparison with one had suggested (sessions, lasting errors) are left out."""
    from mevolve.distill.fit import BINS, OUTCOMES

    control = levels == ("factual",)
    top = "0 = a constant prediction, 100 = every response foreseen" if blind else "100 = as good as a large neural network"
    lines = [f"Score {100 * val['mean']:.2f} on the validation mice ({top}).",
             f"Generation mice: {100 * gen['mean']:.2f}."] if control else [
             f"Score {100 * val['mean']:.2f} on the validation mice (100 = the network's predictions exactly).",
             f"Generation mice: {100 * gen['mean']:.2f}. By level: now {100 * gen['factual']:.1f}, after each possible outcome "
             f"{100 * gen['one_step']:.1f}, after each pair of outcomes {100 * gen['two_step']:.1f}.", "",
             "How one outcome moves the predictions (log-odds; network -> your program; r = agreement across trials).",
             "Side: toward the chosen side (for an ignored trial: away from indifference). Engagement: licking vs ignoring."]
    M = np.sum([np.array(r["detail"]["move"]) for r in records], axis=0)
    for j, name in enumerate(() if control else OUTCOMES):       # the control never sees the teacher's branches
        n, x, y, xx, yy, xy, e, f, ee, ff, ef, _ = M[j]

        def corr(a, b, aa, bb, ab):
            va, vb = aa / n - (a / n) ** 2, bb / n - (b / n) ** 2
            return (ab / n - a * b / n ** 2) / np.sqrt(va * vb) if va > 1e-12 and vb > 1e-12 else float("nan")
        lines.append(f"  {name:17s} side {x / n:+.2f} -> {y / n:+.2f} (r {corr(x, y, xx, yy, xy):.2f}, SD "
                     f"{np.sqrt(max(xx / n - (x / n) ** 2, 0)):.2f} -> {np.sqrt(max(yy / n - (y / n) ** 2, 0)):.2f}); "
                     f"engagement {e / n:+.2f} -> {f / n:+.2f} (r {corr(e, f, ee, ff, ef):.2f})")
    lines += [] if control else shape_lines(records) + pull_lines(records)
    lines += ["", "Predictions for the next trial by context: share of the total error, P(repeat last side) and P(ignore),",
              "mice -> your program:" if control else "network -> your program:"]
    total = sum(np.array(r["detail"]["context"]["trial"])[:, 2].sum() for r in records)
    for name, labels in BINS.items():
        C = np.sum([np.array(r["detail"]["context"][name]) for r in records], axis=0)
        for lab, (n, nr, k, a, b, c, d) in zip(labels, C):
            if n > 200:
                lines.append(f"  {name} {lab:10s} {100 * n / C[:, 0].sum():4.0f}% of trials, {100 * k / total:4.0f}% of error; "
                             f"repeat {a / max(nr, 1):.3f} -> {b / max(nr, 1):.3f}; ignore {c / n:.3f} -> {d / n:.3f}")
    if not blind:
        lines += session_lines(records, "mice" if control else "network")
        lines += error_lines(records, "mice" if control else "network")
    lines += ["", "Fitted parameters across the generation mice (median [10th to 90th percentile]):"]
    for name, (lo, hi) in (bounds or {}).items():
        v = np.array([r["params"][name] for r in records])
        at = float(np.mean((v <= lo + 0.01 * (hi - lo)) | (v >= hi - 0.01 * (hi - lo))))
        q = np.quantile(v, [0.1, 0.5, 0.9])
        lines.append(f"  {name} {q[1]:.3g} [{q[0]:.3g} to {q[2]:.3g}] (bounds {lo:g} to {hi:g})"
                     + (f"  <- at a bound for {at:.0%} of mice" if at > 0.3 else ""))
    return "\n".join(lines)


def evaluate_program(program_path: Path, generation: Path, validation: Path, workers: int, max_params: int,
                     max_latent: int) -> dict:
    """Shinka's metrics for one candidate; raises ``ProgramRejected`` if the static checks fail."""
    from mevolve.search.checks import check_source

    t0 = time.time()
    shape = check_source(Path(program_path).read_text(), max_params, max_latent)
    r = run(program_path, generation, validation, workers, shape)
    val, gen = (explained(r[c], r["levels"]) for c in ("validation", "generation"))
    slim = [{k: x[k] for k in ("mouse", "params", "fit_loss", "iterations", "levels", "choice", "choice_teacher", "seconds")}
            for x in r["validation"]]
    return {"combined_score": 100 * val["mean"],
            "public": {"validation_score": round(100 * val["mean"], 3), "generation_score": round(100 * gen["mean"], 3),
                       **{f"validation_{l}": round(100 * val[l], 2) for l in r["levels"]}, **shape},      # Claude sees these: only what is scored
            "private": {"validation": val, "generation": gen, "validation_choices": choices(r["validation"]),
                        "generation_choices": choices(r["generation"]), "pooled_losses": r["pooled_losses"],
                        "n_starts_used": r["n_chosen"], "seconds": time.time() - t0, "stage_seconds": r["seconds"],
                        "validation_mice": slim},
            "text_feedback": feedback(val, gen, r["generation"], r["bounds"], r["levels"], r["blind"])}
