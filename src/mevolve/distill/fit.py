"""Fit a program to the teacher's predictions, and describe where it departs from them.

Loss: the KL divergence from the teacher's (left, right, ignore) distribution to the program's, averaged
within each level (factual; one-step branches whose outcome did not happen; two-step branches whose first
outcome did not happen), each level divided by the KL of a constant prediction (``REF``) and averaged over
the three levels. 0 = the teacher exactly, 1 = no better than a constant.

Two stages, because single starts get stuck (study 42, round 1). ``pooled_start``: one parameter set for
sessions of many mice, many random starts spread over the bounds, the best refined by L-BFGS. ``fit_mouse``:
each mouse from the best pooled solutions.
"""
from __future__ import annotations

import functools

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from .program import CHOICE, REWARD, Program  # noqa: E402

LEVELS = ("factual", "one_step", "two_step")
OUTCOMES = ("left unrewarded", "left rewarded", "right unrewarded", "right rewarded", "ignored")
BIG = 1e6


def bounded(prog: Program, u):
    return {k: lo + (hi - lo) * jax.nn.sigmoid(u[i]) for i, (k, (lo, hi)) in enumerate(prog.params.items())}


def unbounded(prog: Program, p: dict) -> np.ndarray:
    q = [np.clip((p[k] - lo) / (hi - lo), 1e-5, 1 - 1e-5) for k, (lo, hi) in prog.params.items()]
    return np.log(np.array(q) / (1 - np.array(q)))


TRIAL_RUN = 80    # iterations given to every start of a mouse before only the best goes on
STRIDE = 4        # while fitting, the what-if branches start from every fourth trial; scores use every trial


def predictions(prog: Program, p: dict, outcome, branches: bool = True, stride: int = 1):
    """Log-probabilities at every level for sessions ``outcome`` (S, T; -1 padding steps as an ignore); without
    ``branches``, on the real path only; with ``stride``, the branches of trials 0, stride, 2 stride, ... only."""
    def upd(z, o):
        return jnp.asarray(prog.update(z, CHOICE[o], REWARD[o], p), jnp.float64)

    def logp(z):
        return jax.nn.log_softmax(jnp.asarray(prog.predict(z, p), jnp.float64))

    def session(o):
        z0 = jnp.asarray(prog.init_latents(p), jnp.float64)
        _, z = jax.lax.scan(lambda z, x: (upd(z, x), z), z0, o)
        return z
    z = jax.vmap(session)(jnp.where(outcome < 0, 4, outcome))                    # S,T,k
    five = jnp.arange(5)
    fan = jax.vmap(upd, (None, 0))
    flat = z.reshape(-1, z.shape[-1])
    if not branches:
        return {"factual": jax.vmap(logp)(flat).reshape(*outcome.shape, 3)}, z
    S, T = outcome.shape
    some = z[:, ::stride].reshape(-1, z.shape[-1])
    z1 = jax.vmap(lambda a: fan(a, five))(some)                                  # N,5,k
    z2 = jax.vmap(jax.vmap(lambda a: fan(a, five)))(z1)                          # N,5,5,k
    return {"factual": jax.vmap(logp)(flat).reshape(S, T, 3),
            "one_step": jax.vmap(jax.vmap(logp))(z1).reshape(S, -1, 5, 3),
            "two_step": jax.vmap(jax.vmap(jax.vmap(logp)))(z2).reshape(S, -1, 25, 3)}, z


def weights(outcome) -> dict:
    """Which trials and branches count: every real trial; the branches whose first outcome did not happen."""
    real = (outcome >= 0)
    not_taken = (jnp.arange(5) != outcome[..., None]) & real[..., None]
    return {"factual": real * 1.0, "one_step": not_taken * 1.0, "two_step": jnp.repeat(not_taken, 5, axis=-1) * 1.0}


def kl(target, logq):
    return jnp.sum(jnp.exp(target) * (target - logq), axis=-1)


def level_sums(prog: Program, p: dict, d: dict, branches: bool = True, stride: int = 1) -> dict:
    q, _ = predictions(prog, p, d["outcome"], branches, stride)
    w = weights(d["outcome"])
    step = {"factual": 1, "one_step": stride, "two_step": stride}
    return {l: (jnp.sum(w[l][:, ::step[l]] * kl(d[l][:, ::step[l]], q[l])), jnp.sum(w[l][:, ::step[l]])) for l in q}


def loss(prog: Program, u, d: dict, ref) -> jnp.ndarray:
    """``ref`` holds the constant's KL per level: three levels, or only the first (the control search)."""
    s = level_sums(prog, bounded(prog, u), d, branches=len(ref) > 1, stride=STRIDE)
    return sum(s[l][0] / s[l][1] / r for l, r in zip(LEVELS, ref)) / len(ref)


@functools.lru_cache(maxsize=8)
def _compiled(prog: Program):
    f = lambda u, d, ref: loss(prog, u, d, ref)     # noqa: E731
    return jax.jit(f), jax.jit(jax.value_and_grad(f))


def minimize(prog: Program, u0, d: dict, ref, maxiter: int) -> tuple[np.ndarray, float, int]:
    from scipy.optimize import minimize as sp_minimize

    _, vg = _compiled(prog)

    def fun(u):
        v, g = vg(jnp.asarray(u), d, ref)
        v, g = float(v), np.asarray(g, float)
        return (v, g) if np.isfinite(v) and np.isfinite(g).all() else (BIG, np.zeros_like(g))
    r = sp_minimize(fun, u0, jac=True, method="L-BFGS-B", bounds=[(-12, 12)] * len(u0),
                    options={"maxiter": maxiter, "ftol": 1e-7, "gtol": 1e-6})
    return r.x, float(r.fun), int(r.nit)


def pooled_start(prog: Program, d: dict, ref, seed: int, n_screen: int = 32, maxiter: int = 120) -> tuple[list, float]:
    """The best of ``n_screen`` random parameter sets (uniform within the bounds), refined."""
    ref, d = tuple(ref), {k: v for k, v in d.items() if k != "teacher"}
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.03, 0.97, (n_screen, len(prog.params)))
    us = np.log(x / (1 - x))
    f, _ = _compiled(prog)
    values = np.array([float(f(jnp.asarray(u), d, ref)) for u in us])
    values[~np.isfinite(values)] = BIG
    u, v, _ = minimize(prog, us[int(np.argmin(values))], d, ref, maxiter)
    return u.tolist(), v


# --- diagnostics -------------------------------------------------------------------------------------------

def side(lp):
    return lp[..., 1] - lp[..., 0]


def engage(lp):
    return np.logaddexp(lp[..., 0], lp[..., 1]) - lp[..., 2]


def contexts(outcome: np.ndarray) -> dict[str, np.ndarray]:
    """Per real trial of one session, the bins of what happened before it (label index, -1 = none)."""
    n = len(outcome)
    out = {k: np.full(n, -1) for k in ("last outcome", "same-side run", "losses in a row", "ignores in a row", "trial")}
    run = losses = ign = 0
    last = None
    for t in range(n):
        out["trial"][t] = np.searchsorted([10, 50, 200, 400], t, side="right")
        out["ignores in a row"][t] = [0, 1, 2, 2][ign] if ign < 4 else 3
        if last is not None:
            out["last outcome"][t] = (1 if rew else 0) if ign == 0 else 2
            out["same-side run"][t] = np.searchsorted([1, 2, 4, 9], run, side="left")
            out["losses in a row"][t] = min(losses, 4)
        o = outcome[t]
        if o == 4:
            ign += 1
            continue
        ign, s, rew = 0, o // 2, o % 2
        run = run + 1 if s == last else 1
        losses = 0 if rew else (losses + 1 if s == last else 1)
        last = s
    return out


BINS = {"last outcome": ("unrewarded", "rewarded", "ignored"),
        "same-side run": ("1", "2", "3-4", "5-9", "10+"),
        "losses in a row": ("0", "1", "2", "3", "4+"),
        "ignores in a row": ("0", "1", "2-3", "4+"),
        "trial": ("1-10", "11-50", "51-200", "201-400", "401+")}


SIDE_EDGES = (-3, -1.5, 0, 1.5, 3)          # log-odds of the side the outcome chose, before the outcome
STRENGTH_EDGES = (0.5, 1.5, 3)              # |side log-odds| before an ignored trial
PULL_EDGES = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])      # finer, to hold the preference equal
ENGAGE_EDGES = (0, 1.5, 3)                  # log-odds of licking against ignoring, before the outcome
FEATURES = ("rewarded on the trial before", "a switch on the trial before", "rewards in the last 10 trials",
            "share of the last 20 licks on the chosen side", "same-side run length (log)", "losses in a row",
            "trials since the last reward (log)", "ignored trials in the last 20", "trial number / 100")


def history(outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per real trial of one session, what happened before it (``FEATURES``); the share of recent licks is given for
    the right side (second array) because it depends on which side the outcome chooses."""
    n = len(outcome)
    F, right = np.zeros((n, len(FEATURES))), np.zeros(n)
    licks, rewards, ignores = [], [], []
    run, losses, since, last, switched, rew = 0, 0, 0, None, 0.0, 0.0
    for t in range(n):
        F[t] = (rew, switched, sum(rewards[-10:]), 0.0, np.log1p(run), min(losses, 6), np.log1p(since), sum(ignores[-20:]), t / 100)
        right[t] = np.mean(licks[-20:]) if licks else 0.5
        o = outcome[t]
        ignores.append(o == 4)
        if o == 4:
            rewards.append(0)
            since += 1
            continue
        s, rew = o // 2, float(o % 2)
        switched = float(last is not None and s != last)
        run = run + 1 if s == last else 1
        losses = 0 if rew else (losses + 1 if s == last else 1)
        since = 0 if rew else since + 1
        last = s
        licks.append(s)
        rewards.append(rew)
    return F, right


def update_maps(d: dict, q: dict) -> dict:
    """Sums for the shape of the update on one mouse's score sessions: how far each outcome moves the side and the
    engagement log-odds, by where the teacher stands before it (``map``: n, teacher, program and squares), and the
    normal equations of what the program's side move misses on the history before it (``miss``)."""
    maps = {"rewarded": np.zeros((6, 5)), "unrewarded": np.zeros((6, 5)), "ignored": np.zeros((4, 5)),
            **{f"engagement, {k}": np.zeros((4, 5)) for k in ("rewarded", "unrewarded", "ignored")}}
    k = len(FEATURES) + 1
    miss = {o: [np.zeros((k, k)), np.zeros(k), 0.0, 0] for o in ("rewarded", "unrewarded")}

    def add(M, b, x, y):
        for j in range(len(M)):
            i = b == j
            M[j] += [i.sum(), x[i].sum(), y[i].sum(), (x[i] ** 2).sum(), (y[i] ** 2).sum()]
    for s in range(d["outcome"].shape[0]):
        o = d["outcome"][s]
        n = int((o >= 0).sum())
        if not n:
            continue
        t0, g0 = d["factual"][s, :n].astype(float), q["factual"][s, :n]
        t1, g1 = d["one_step"][s, :n].astype(float), q["one_step"][s, :n]
        F, right = history(o[:n].astype(int))
        for j in range(4):
            sgn, name = (1 if j >= 2 else -1), ("rewarded" if j % 2 else "unrewarded")
            x, y = sgn * (side(t1[:, j]) - side(t0)), sgn * (side(g1[:, j]) - side(g0))
            add(maps[name], np.searchsorted(SIDE_EDGES, sgn * side(t0)), x, y)
            Z = F.copy()
            Z[:, 3] = right if j >= 2 else 1 - right
            Z = np.c_[np.ones(n), Z]
            m = miss[name]
            m[0] += Z.T @ Z
            m[1] += Z.T @ (x - y)
            m[2] += float(((x - y) ** 2).sum())
            m[3] += n
            add(maps[f"engagement, {name}"], np.searchsorted(ENGAGE_EDGES, engage(t0)), engage(t1[:, j]) - engage(t0),
                engage(g1[:, j]) - engage(g0))
        sgn = np.sign(side(t0))
        add(maps["ignored"], np.searchsorted(STRENGTH_EDGES, np.abs(side(t0))), sgn * (side(t1[:, 4]) - side(t0)),
            sgn * (side(g1[:, 4]) - side(g0)))
        add(maps["engagement, ignored"], np.searchsorted(ENGAGE_EDGES, engage(t0)), engage(t1[:, 4]) - engage(t0),
            engage(g1[:, 4]) - engage(g0))
    return {"map": {a: v.tolist() for a, v in maps.items()}, "miss": {a: [v[0].tolist(), v[1].tolist(), v[2], v[3]] for a, v in miss.items()}}


def pull_maps(d: dict, q: dict) -> dict:
    """The pull of a second lick's reward: the side log-odds after a rewarded right lick minus those after a rewarded
    left lick, for both possible first licks of every trial. Per first lick (rewarded or not; with or against the
    teacher's preference), by the strength of the preference after it, teacher and program each by its own (``table``:
    n, sum of the pull); and per outcome of the first lick, normal equations of the change of the pull with the
    surprise of the first lick at equal preference, over pairs of first licks on the same trial (``slope``)."""
    o = d["outcome"]
    real = o >= 0
    x = side(d["factual"][real].astype(float))
    s = 1 / (1 + np.exp(np.stack([-x, x], 1)))                    # surprise of a left and of a right lick
    out = {}
    for r, name in ((1, "rewarded"), (0, "unrewarded")):
        out[name] = {"table": np.zeros((2, 2, len(STRENGTH_EDGES) + 1, 2)), "slope": []}
        for who, v in enumerate((d, q)):
            two = np.asarray(v["two_step"])[real].astype(float).reshape(-1, 5, 5, 3)
            after = np.abs(side(np.asarray(v["one_step"])[real].astype(float))[:, [r, 2 + r]])
            pull = (side(two[:, :, 3]) - side(two[:, :, 1]))[:, [r, 2 + r]]
            b = np.searchsorted(STRENGTH_EDGES, after)
            for j, pick in enumerate((s < 0.3, s > 0.7)):
                np.add.at(out[name]["table"][who, j], b[pick], np.c_[np.ones(pick.sum()), pull[pick]])
            hot = np.eye(len(PULL_EDGES) + 1)[np.searchsorted(PULL_EDGES, after)]
            X = np.c_[(hot[:, 1] - hot[:, 0])[:, 1:], s[:, 1] - s[:, 0]]
            out[name]["slope"].append([(X.T @ X).tolist(), (X.T @ (pull[:, 1] - pull[:, 0])).tolist(), float(pull.sum()), pull.size])
        out[name]["table"] = out[name]["table"].tolist()
    return out


def diagnose(d: dict, q: dict, engaged_only: bool = False) -> dict:
    """Sums over one mouse's score sessions: by context (teacher and program P(repeat), P(ignore), KL) and by
    one-step outcome (how far the side and engagement log-odds move, teacher against program). ``engaged_only``:
    the target is what the mouse did, so P(repeat) is taken on the trials it did not ignore."""
    sessions = []       # per session: trials, mean P(repeat) and P(ignore), teacher and program
    ctx = {k: np.zeros((len(v), 7)) for k, v in BINS.items()}     # n, n_repeat, KL, P_rep teacher/program, P_ign t/p
    move = np.zeros((5, 12))     # per outcome: n, then sums for side (t, p, tt, pp, tp) and engagement (same)
    for s in range(d["outcome"].shape[0]):
        o = d["outcome"][s]
        n = int((o >= 0).sum())
        if not n:
            continue
        o = o[:n].astype(int)
        t, g = d["factual"][s, :n].astype(float), q["factual"][s, :n]
        k = (np.exp(t) * (t - g)).sum(-1)
        last = np.full(n, -1)
        seen = -1
        for i in range(n):
            last[i] = seen
            if o[i] < 4:
                seen = o[i] // 2
        pt, pg = np.exp(t), np.exp(g)
        has = (last >= 0) & ((o < 4) if engaged_only else True)
        idx = np.where(has, last, 0)
        rep_t = pt[np.arange(n), idx] / (pt[:, 0] + pt[:, 1])
        rep_g = pg[np.arange(n), idx] / (pg[:, 0] + pg[:, 1])
        if has.sum() >= 50:
            sessions.append([n, rep_t[has].mean(), rep_g[has].mean(), pt[:, 2].mean(), pg[:, 2].mean()])
        for name, b in contexts(o).items():
            for j in range(len(BINS[name])):
                m = b == j
                r = m & has
                ctx[name][j] += [m.sum(), r.sum(), k[m].sum(), rep_t[r].sum(), rep_g[r].sum(), pt[m, 2].sum(), pg[m, 2].sum()]
        for j in range(5):
            a_t, a_g = d["one_step"][s, :n, j].astype(float), q["one_step"][s, :n, j]
            sgn = np.where(j < 2, -1.0, 1.0) if j < 4 else np.sign(side(t))        # toward the chosen side; for an
            x, y = sgn * (side(a_t) - side(t)), sgn * (side(a_g) - side(g))        # ignore: away from indifference
            e, f = engage(a_t) - engage(t), engage(a_g) - engage(g)
            move[j] += [n, x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum(),
                        e.sum(), f.sum(), (e * e).sum(), (f * f).sum(), (e * f).sum(), 0]
    return {"context": {k: v.tolist() for k, v in ctx.items()}, "move": move.tolist(), "sessions": np.array(sessions, float).tolist()}


ERROR_STRIDE = 8                            # the errors of every eighth trial go into the feedback
SPANS = (3, 10, 30, 100, 300)               # trials over which the history traces of the error rows fade
TRACES = ("reward rate", "loss rate", "ignore rate", "right minus left licks", "right minus left rewards")


def error_rows(prog: Program, d: dict, q: dict, z: np.ndarray, engaged_only: bool = False) -> dict:
    """Every eighth trial of one mouse's score sessions: the error of P(right | lick) and P(ignore), target minus program,
    and what may predict it: the program's log-odds and latent variables, traces of the history, the trial number.
    ``lag``: per span, the sums that give the correlation of each error with itself that many trials later. With
    ``engaged_only`` (the target is what the mouse did) the side error of an ignored trial is not defined: NaN."""
    names = ["your side log-odds", "your licking log-odds", *(f"your {n}" for n in prog.latent_names),
             *(f"{t}, last ~{k}" for k in SPANS for t in TRACES), "trial number"]
    rows, lag = [], np.zeros((len(SPANS), 2, 4))
    for s in range(d["outcome"].shape[0]):
        n = int((d["outcome"][s] >= 0).sum())
        if not n:
            continue
        o = d["outcome"][s, :n].astype(int)
        t, g = d["factual"][s, :n].astype(float), q["factual"][s, :n].astype(float)
        err = np.stack([1 / (1 + np.exp(-side(t))) - 1 / (1 + np.exp(-side(g))), np.exp(t[:, 2]) - np.exp(g[:, 2])], 1)
        if engaged_only:
            err[o == 4, 0] = np.nan
        hot = np.eye(5)[o]
        tr = np.zeros((n, len(SPANS), 5))
        for j, k in enumerate(SPANS):
            keep = np.exp(-1 / k)
            for i in range(1, n):
                tr[i, j] = keep * tr[i - 1, j] + (1 - keep) * hot[i - 1]
            if n > k:
                a, b = err[:-k], err[k:]
                ok = ~np.isnan(a) & ~np.isnan(b)
                lag[j] += np.stack([np.where(ok, v, 0).sum(0) for v in (a * b, a * a, b * b, np.ones_like(a))], 1)
        l0, l1, r0, r1, ig = np.moveaxis(tr, -1, 0)
        X = np.stack([l1 + r1, l0 + r0, ig, r0 + r1 - l0 - l1, r1 - l1], -1).reshape(n, -1)
        rows.append(np.c_[err, side(g), engage(g), z[s, :n], X, np.arange(n)][::ERROR_STRIDE])
    R = np.concatenate(rows)
    return {"names": names, "rows": [[None if np.isnan(v) else float(f"{v:.4g}") for v in r] for r in R], "lag": lag.tolist()}


def choice_log_lik(d: dict, lp: np.ndarray) -> dict:
    """The mouse's own choices on its score sessions: 3-way, and left/right on engaged trials."""
    o = np.asarray(d["outcome"]).astype(int)
    real, eng = o >= 0, (o >= 0) & (o < 4)
    c = np.where(o == 4, 2, o // 2)
    three = np.take_along_axis(lp, np.where(real, c, 0)[..., None], -1)[..., 0]
    lr = three - np.logaddexp(lp[..., 0], lp[..., 1])
    return {"three": float(three[real].sum()), "n_three": int(real.sum()), "lr": float(lr[eng].sum()), "n_lr": int(eng.sum())}


def fit_mouse(prog: Program, d: dict, starts: list, ref, maxiter: int = 80, detail: bool = True) -> dict:
    """Fit on the mouse's fit sessions from each start, keep the lowest loss, score its score sessions."""
    ref = tuple(ref)
    teacher = np.asarray(d.get("teacher", d["factual"])[1], float)      # the teacher's own predictions, for its choice score
    d = {k: v for k, v in d.items() if k != "teacher"}
    fit = {k: jnp.asarray(v[0]) for k, v in d.items() if k != "mouse"}
    held = {k: v[1] for k, v in d.items() if k != "mouse"}
    if len(starts) > 1:             # a trial run from every start; only the best goes on
        starts = [min((minimize(prog, np.array(u), fit, ref, min(TRIAL_RUN, maxiter)) for u in starts), key=lambda r: r[1])[0]]
    best = minimize(prog, np.array(starts[0]), fit, ref, maxiter)
    p = bounded(prog, jnp.asarray(best[0]))
    q, z = _predict(prog)(p, jnp.asarray(held["outcome"]))
    q = {k: np.asarray(v) for k, v in q.items()}
    w = {k: np.asarray(v) for k, v in weights(jnp.asarray(held["outcome"])).items()}
    out = {"mouse": d["mouse"], "params": {k: float(v) for k, v in p.items()}, "fit_loss": best[1], "iterations": best[2],
           "levels": {}}
    fw = {k: np.asarray(v) for k, v in weights(fit["outcome"]).items()}
    for l in LEVELS:
        mean = np.log((np.exp(np.asarray(fit[l], float)) * fw[l][..., None]).reshape(-1, 3).sum(0) / fw[l].sum())
        t = held[l].astype(float)
        out["levels"][l] = [float((w[l] * (np.exp(t) * (t - q[l])).sum(-1)).sum()), float(w[l].sum()),
                            float((w[l] * (np.exp(t) * (t - mean)).sum(-1)).sum())]     # KL sum, count, constant's KL sum
    out["choice"] = choice_log_lik(held, q["factual"])
    out["choice_teacher"] = choice_log_lik(held, teacher)
    if detail:
        out["detail"] = diagnose(held, q, engaged_only=len(ref) == 1)
        out["detail"]["error"] = error_rows(prog, held, q, np.asarray(z), engaged_only=len(ref) == 1)
        if len(ref) > 1:
            out["detail"].update(update_maps(held, q))
            out["detail"]["pull"] = pull_maps(held, q)
    return out


@functools.lru_cache(maxsize=8)
def _predict(prog: Program):
    return jax.jit(lambda p, o: predictions(prog, p, o))
