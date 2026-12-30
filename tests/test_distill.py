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
