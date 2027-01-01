"""The distillation evaluator (mevolve.distill): recovery on a known program, the payload, the config."""
import json
from pathlib import Path

import numpy as np
import pytest

from mevolve.distill import fit, program, search
from mevolve.distill.payload import Payload, build
from mevolve.search.checks import ProgramRejected, check_source

PROGRAMS = Path(program.__file__).parent / "programs"
S, T = 3, 96


def simulate(prog, p, rng):
    """One session of outcomes sampled from the program itself."""
    z, out = np.asarray(prog.init_latents(p)), []
    for _ in range(T):
        logits = np.asarray(prog.predict(z, p))
        q = np.exp(logits - logits.max())
        c = rng.choice(3, p=q / q.sum())
        o = 4 if c == 2 else 2 * c + int(rng.random() < 0.4)
        out.append(o)
        z = np.asarray(prog.update(z, program.CHOICE[o], program.REWARD[o], p))
    return np.array(out)


@pytest.fixture(scope="module")
def targets(tmp_path_factory):
    """Two mice whose "teacher" is q_learning3 with known parameters."""
    prog = program.load(PROGRAMS / "q_learning3.py")
    root = tmp_path_factory.mktemp("targets")
    for m in range(2):
        rng = np.random.default_rng(m)
        p = {k: lo + (hi - lo) * rng.uniform(0.35, 0.6) for k, (lo, hi) in prog.params.items()}
        sessions = [simulate(prog, p, rng) for _ in range(2 * S)]
        q, _ = fit.predictions(prog, p, np.stack(sessions))
        np.savez(root / f"m{m}.npz", session_ids=np.array([f"s{i}" for i in range(2 * S)]),
                 role=np.array(["tuned", "scored"] * S), bounds=np.arange(2 * S + 1) * T, outcome=np.concatenate(sessions),
                 **{k: np.asarray(v, np.float32).reshape(-1, *v.shape[2:]) for k, v in q.items()})
    build(root, ["m0", "m1"], root / "payload", sessions=S, trials=T)
    return root / "payload"


def test_payload_marks_padding_and_reference(targets):
    pay = Payload(targets)
    assert pay.mouse(0)["outcome"].shape == (2, S, T) and (pay.mouse(0)["outcome"] >= 0).all()
    assert all(pay.meta["ref"][l] > 0 for l in fit.LEVELS)


def test_fit_recovers_the_teacher_and_the_constant_scores_zero(targets):
    pay, prog = Payload(targets), program.load(PROGRAMS / "q_learning3.py")
    ref = [pay.meta["ref"][l] for l in fit.LEVELS]
    u, v = fit.pooled_start(prog, {k: np.asarray(a) for k, a in pay.pooled(2, 2).items()}, ref, seed=0)
    r = fit.fit_mouse(prog, pay.mouse(0), [u], ref)
    assert all(kl < 0.05 * const for kl, _, const in r["levels"].values())     # > 95% explained on held-out sessions
    assert r["choice"]["n_three"] == S * T


def test_the_control_scores_choices_only_and_never_shows_the_branches(targets, tmp_path):
    """With --choices the target is what the mouse did, 100 is the teacher, and the feedback has no what-if table."""
    from mevolve.distill import evaluate

    build(targets.parent, ["m0", "m1"], tmp_path / "c", sessions=S, trials=T, choices=True)
    pay, prog = Payload(tmp_path / "c"), program.load(PROGRAMS / "q_learning3.py")
    ref = [pay.meta["ref"]["factual"]]
    assert pay.levels == ("factual",)
    u, _ = fit.pooled_start(prog, {k: np.asarray(a) for k, a in pay.pooled(2, 2).items()}, ref, seed=0)
    recs = [fit.fit_mouse(prog, pay.mouse(m), [u], ref) for m in range(2)]
    e = evaluate.explained(recs, pay.levels)
    assert 0.6 < e["mean"] < 1.3        # near the teacher's own value: the teacher here is the generating program
    text = evaluate.feedback(e, e, recs, {k: v for k, v in prog.params.items()}, pay.levels)
    assert "mice -> your program" in text and "How one outcome" not in text


def test_a_blind_search_holds_nothing_of_the_teacher(targets, tmp_path):
    """No teacher in the payload, the metrics, the feedback or the task; the score is the share of the constant's loss removed."""
    from mevolve.distill import evaluate
    from mevolve.distill.prompt import task_message

    with pytest.raises(ValueError, match="own choices"):
        build(targets.parent, ["m0"], tmp_path / "x", sessions=S, trials=T, blind=True)
    for c, mice in (("g", ["m0", "m1"]), ("v", ["m1", "m0"])):
        build(targets.parent, mice, tmp_path / c, sessions=S, trials=T, choices=True, blind=True)
        pay = Payload(tmp_path / c)
        assert pay.blind and "teacher" not in pay.arrays and not pay.arrays["one_step"].any() and not pay.arrays["two_step"].any()
    prog = program.load(PROGRAMS / "q_learning3.py")
    ref = [pay.meta["ref"]["factual"]]
    u, _ = fit.pooled_start(prog, {k: np.asarray(a) for k, a in pay.pooled(2, 2).items()}, ref, seed=0)
    recs = [fit.fit_mouse(prog, pay.mouse(m), [u], ref) for m in range(2)]
    e = evaluate.explained(recs, pay.levels)
    assert set(e) == {"factual", "mean"}
    assert e["mean"] == pytest.approx(1 - sum(r["levels"]["factual"][0] for r in recs) / sum(r["levels"]["factual"][2] for r in recs))
    text = evaluate.feedback(e, e, recs, {k: v for k, v in prog.params.items()}, pay.levels, blind=True)
    assert "mice -> your program" in text
    task = task_message(True, 18, 6, 0.08, control=True, hints=False, blind=True).replace("no files or network", "")
    for word in ("network", "GRU", "teacher", "Sessions of the same mouse", "What predicts the errors", "after 100 trials", "one session of a mouse", "weighted trace"):
        assert word not in text and word not in task, word


def test_claude_sees_only_the_scored_levels(targets, tmp_path):
    from mevolve.distill import evaluate

    build(targets.parent, ["m0", "m1"], tmp_path / "c", sessions=S, trials=T, choices=True)
    m = evaluate.evaluate_program(PROGRAMS / "q_learning3.py", tmp_path / "c", tmp_path / "c", 2, 14, 6)
    assert [k for k in m["public"] if k.startswith("validation_")] == ["validation_score", "validation_factual"]


def test_the_taken_branch_is_not_scored():
    w = fit.weights(np.array([[0, 4, -1]]))
    assert np.asarray(w["one_step"]).sum(-1).tolist() == [[4.0, 4.0, 0.0]]
    assert np.asarray(w["two_step"]).sum(-1).tolist() == [[20.0, 20.0, 0.0]]


@pytest.mark.parametrize("path", sorted(PROGRAMS.glob("*.py")), ids=lambda p: p.stem)
def test_seed_programs_pass_the_checks(path):
    check_source(path.read_text(), 14, 6)
    program.check_shapes(program.load(path))


def test_two_logits_are_rejected(tmp_path):
    src = (PROGRAMS / "template.py").read_text().replace("jnp.array([-side / 2, side / 2, ignore])", "jnp.array([-side, side])")
    (tmp_path / "p.py").write_text(src)
    with pytest.raises(ProgramRejected, match="predict"):
        program.check_shapes(program.load(tmp_path / "p.py"))


def test_config_takes_payloads_not_a_freeze(targets, tmp_path):
    from mevolve.search.run import load_config

    base = {"results_dir": str(tmp_path / "r"), "out_dir": str(tmp_path / "o"), "evaluator": "distill", "generation": str(targets),
            "validation": str(targets), "workers": 1, "max_evaluation_jobs": 1, "seeds": []}
    (tmp_path / "c.json").write_text(json.dumps(base))
    config = load_config(tmp_path / "c.json")
    assert set(search.eval_args(config)) == {"generation", "validation", "workers", "max_params", "max_latent"}
    assert "3 logits" in search.task_message(config)
    (tmp_path / "c.json").write_text(json.dumps({**base, "freeze": "f"}))
    with pytest.raises(ValueError, match="payload"):
        load_config(tmp_path / "c.json")


def test_the_feedback_finds_a_planted_interaction_and_stays_silent_about_noise():
    """An error of P(ignore) that needs two quantities together; the side error is noise."""
    from mevolve.distill import evaluate

    rng = np.random.default_rng(0)
    names = ["your side log-odds", "your licking log-odds", "your value", *(f"{t}, last ~{k}" for k in fit.SPANS for t in fit.TRACES), "trial number"]
    records = []
    for _ in range(8):
        X = rng.normal(size=(600, len(names)))
        a, b = X[:, names.index("reward rate, last ~3")], X[:, names.index("ignore rate, last ~100")]
        err = np.c_[rng.normal(0, 0.05, 600), 0.05 * np.sign(a) * np.sign(b) + rng.normal(0, 0.05, 600)]
        lag = np.ones((len(fit.SPANS), 2, 4)) * [0.5, 1, 1, 1]
        records.append({"detail": {"error": {"names": names, "rows": np.c_[err, X].tolist(), "lag": lag.tolist()}}})
    side, ignore = "\n".join(evaluate.error_lines(records, "network")).split("P(ignore):")
    assert "reward rate, last ~3 (rows) with ignore rate, last ~100 (columns)" in ignore and ignore.count("(rows)") == 1
    assert "(rows)" not in side and "0.50 after 100 trials" in side


def test_error_rows_line_up_with_the_history(targets):
    pay, prog = Payload(targets), program.load(PROGRAMS / "q_learning3.py")
    d = {k: v[1] for k, v in pay.mouse(0).items() if k != "mouse"}
    p = {k: (lo + hi) / 2 for k, (lo, hi) in prog.params.items()}
    q, z = fit.predictions(prog, p, d["outcome"])
    q = {k: np.asarray(v) for k, v in q.items()}
    r = fit.error_rows(prog, d, q, np.asarray(z))
    R, at = np.array(r["rows"], float), r["names"].index
    assert R.shape == (S * T // fit.ERROR_STRIDE, 2 + len(r["names"])) and np.isfinite(R).all()
    assert np.abs(R[0, 2 + at("reward rate, last ~3"):]).max() == 0          # nothing before the first trial
    o = d["outcome"][0, :8].astype(int)
    want = sum((1 - np.exp(-1 / 3)) * np.exp(-(7 - i) / 3) * (o[i] in (1, 3)) for i in range(8))
    assert R[1, 2 + at("reward rate, last ~3")] == pytest.approx(want, rel=1e-3)
    mice = fit.error_rows(prog, d, q, np.asarray(z), engaged_only=True)["rows"]
    assert [x[0] is None for x in mice] == (d["outcome"].reshape(-1)[::fit.ERROR_STRIDE] == 4).tolist()


def test_without_hints_the_task_names_neither_mechanism():
    from mevolve.distill.prompt import task_message

    full, bare = (task_message(False, 18, 6, 0.1, hints=h) for h in (True, False))
    assert "overwrite a preference" in full and "adapts to each session" in full
    assert not any(w in bare for w in ("surpris", "overwrite", "adapts to each session", "behaves today"))
    assert "from one session of a mouse to the next" in bare and "The last table looks for" in bare


@pytest.mark.parametrize("gain_falls", (False, True))
def test_the_pull_of_the_next_reward_tells_a_lower_gain_from_a_weaker_memory(gain_falls):
    """Both teachers end each first lick at the same preference; only a falling gain also weakens the second reward."""
    rng = np.random.default_rng(0)
    lp = lambda x: np.stack([-x / 2, x / 2, np.full_like(x, -3.0)], -1)          # noqa: E731
    x = rng.normal(0, 2, (1, 4000))
    pull = np.full((*x.shape, 5), 4.0)
    if gain_falls:
        surprise = 1 / (1 + np.exp(np.stack([-x, -x, x, x, 0 * x], -1)))
        pull = pull * (1 - 0.25 * surprise)
    after = rng.normal(0, 2, (*x.shape, 5))
    two = np.repeat(after[..., None], 5, -1)
    two[..., 1] -= pull / 2
    two[..., 3] += pull / 2
    d = {"outcome": np.zeros(x.shape, int), "factual": lp(x), "one_step": lp(after), "two_step": lp(two).reshape(*x.shape, 25, 3)}
    from mevolve.distill import evaluate

    text = "\n".join(evaluate.pull_lines([{"detail": {"pull": fit.pull_maps(d, d)}}]))
    change = float(text.split("changes the pull of the next reward by")[1].split("%")[0])
    assert (-32 < change < -24) if gain_falls else abs(change) < 1
