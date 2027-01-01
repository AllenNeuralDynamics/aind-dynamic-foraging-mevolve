"""The launch config: variables from the job expand, unknown keys and unset variables fail."""
import json

import pytest

pytest.importorskip("shinka")

from mevolve.search import run  # noqa: E402

BASE = {"results_dir": "$RUN_TMP/medium", "out_dir": "$RUN_OUT/medium", "freeze": "/f", "cohorts": "$RUN_VARIANT/c.json",
        "generation": "smoke_generation", "validation": "smoke_validation", "workers": 1, "max_evaluation_jobs": 1,
        "wandb": {"group": "engine-smoke@$RUN_ID", "name": "medium"}}


def write(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_job_variables_expand(tmp_path, monkeypatch):
    for k, v in {"RUN_TMP": "/scratch/fast/1", "RUN_OUT": "/out", "RUN_VARIANT": "/v", "RUN_ID": "20261103-010203"}.items():
        monkeypatch.setenv(k, v)
    config = run.load_config(write(tmp_path, BASE))
    assert config["results_dir"] == "/scratch/fast/1/medium" and config["cohorts"] == "/v/c.json"
    assert config["wandb"]["group"] == "engine-smoke@20261103-010203"
    assert config["model"] == "claude-sonnet-5-6" and config["n_proposals"] == 10


def test_unset_variable_and_unknown_key_fail(tmp_path, monkeypatch):
    monkeypatch.delenv("RUN_TMP", raising=False)
    with pytest.raises(ValueError, match="unset variable"):
        run.load_config(write(tmp_path, BASE))
    with pytest.raises(ValueError, match="unknown config keys"):
        run.load_config(write(tmp_path, {**BASE, "results_dir": "/r", "out_dir": "/o", "cohorts": "/c", "wandb": None,
                                         "efort": "high"}))


def test_pricing_snapshot_makes_the_claude_models_known(tmp_path):
    run.write_pricing_snapshot(tmp_path)
    from shinka.pricing.catalog import load_run_pricing_snapshot

    snapshot = load_run_pricing_snapshot(tmp_path)
    assert snapshot is not None
    entry = snapshot.catalog.get_by_name("claude-sonnet-5-6")
    assert entry.input_price == pytest.approx(2e-6) and entry.output_price == pytest.approx(1e-5)


def test_a_lost_copy_fails_a_good_run_but_not_a_failed_one(tmp_path, monkeypatch, capsys):
    import shutil

    from mevolve.search import run

    def full(*a, **k):
        raise OSError("No space left on device")
    monkeypatch.setattr(shutil, "copytree", full)
    with pytest.raises(OSError, match="No space"):
        run.keep_outputs(tmp_path / "results", tmp_path / "out", run_failed=False)
    run.keep_outputs(tmp_path / "results", tmp_path / "out", run_failed=True)     # the run's error wins
    assert "copy to" in capsys.readouterr().err


def test_generations_that_never_ran_count_as_proposals(tmp_path):
    from mevolve.search import report

    for g in (1, 5):
        (tmp_path / f"gen_{g}").mkdir()
        (tmp_path / f"gen_{g}" / "failure.json").write_text("{}")
    (tmp_path / "gen_2").mkdir()            # a generation with a program row has no failure.json
    assert report.failed_generations(tmp_path) == {1, 5}


def test_one_repair_attempt_reaches_shinka(tmp_path, monkeypatch):
    import shinka.core

    from mevolve.search import run

    assert run.DEFAULTS["max_patch_attempts"] == 2
    seen = {}

    class Stop(Exception):
        pass

    def record(**kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(shinka.core, "EvolutionConfig", record)
    config = {**run.DEFAULTS, "results_dir": str(tmp_path), "max_usd": 1.0}
    with pytest.raises(Stop):
        run.build_runner(config, "TASK")
    assert seen["max_patch_attempts"] == 2 and seen["max_patch_resamples"] == 1


def test_the_limits_reach_the_evaluation(tmp_path, monkeypatch):
    import shinka.launch

    from mevolve.search import run

    seen = {}

    class Stop(Exception):
        pass

    def record(**kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(shinka.launch, "LocalJobConfig", record)
    config = {**run.DEFAULTS, "results_dir": str(tmp_path), "freeze": "/f", "cohorts": "/c", "generation": "g",
              "validation": "v", "max_params": 12, "max_latent": 8}
    with pytest.raises(Stop):
        run.build_runner(config, "TASK")
    assert seen["extra_cmd_args"]["max_params"] == 12 and seen["extra_cmd_args"]["max_latent"] == 8
    assert run.DEFAULTS["max_params"] == 8 and run.DEFAULTS["max_latent"] == 6


def test_a_cached_seed_is_held_to_the_runs_limits(tmp_path, monkeypatch):
    from mevolve.search import run, shinka_eval
    from mevolve.search.checks import ProgramRejected

    for k in ("generation", "validation"):
        (tmp_path / f"{k}.json.gz").write_bytes(k.encode())
    monkeypatch.setattr(shinka_eval, "evaluate_program", lambda *a, **k: {"combined_score": 70.0})
    nine = ('import jax.numpy as jnp\nPARAMS = {' + ", ".join(f'"p{i}": (0.0, 1.0)' for i in range(9)) + '}\n'
            'N_LATENT = 1\nLATENT_NAMES = ("x",)\ndef init_latents(p, session): return jnp.zeros(1)\n'
            'def predict(latents, p): return jnp.array([0.0, p["p0"]])\ndef update(latents, choice, reward, p): return latents\n')
    config = {**run.DEFAULTS, "results_dir": str(tmp_path / "r"), "seed_cache": str(tmp_path / "cache"), "max_params": 12,
              "simulated": {k: str(tmp_path / f"{k}.json.gz") for k in ("generation", "validation")}}
    assert run.seed_metrics("big", nine, config) == {"combined_score": 70.0}            # scored and cached at 12
    assert run.seed_metrics("big", nine, config) == {"combined_score": 70.0}            # a hit at 12
    with pytest.raises(ProgramRejected, match="at most 8"):
        run.seed_metrics("big", nine, {**config, "max_params": 8})                       # the same hit at 8


def test_srun_slots_are_checked_against_the_allocation_not_the_first_node(tmp_path, monkeypatch):
    cfg = {**BASE, "results_dir": "/r", "out_dir": "/o", "cohorts": "/c", "wandb": None, "eval_launch": "srun",
           "stage_dir": "/s", "workers": 12, "max_evaluation_jobs": 32}
    monkeypatch.setattr(run.os, "cpu_count", lambda: 32)       # the batch step on a small node
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "9")
    monkeypatch.setenv("SLURM_NTASKS", "32")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "24")
    assert run.load_config(write(tmp_path, cfg))["max_evaluation_jobs"] == 32
    monkeypatch.setenv("SLURM_NTASKS", "16")
    with pytest.raises(ValueError, match="exceed the 16 slots"):
        run.load_config(write(tmp_path, cfg))
    monkeypatch.setenv("SLURM_NTASKS", "32")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    with pytest.raises(ValueError, match="a slot has 16"):
        run.load_config(write(tmp_path, cfg))


def test_a_search_may_use_several_models_and_refuses_one_without_a_price(tmp_path):
    base = {**BASE, "results_dir": "/r", "out_dir": "/o", "cohorts": "/c", "wandb": None}
    both = ["claude-opus-5-6", "claude-sonnet-5-6"]
    assert run.models(run.load_config(write(tmp_path, {**base, "model": both}))) == both
    assert run.models(run.load_config(write(tmp_path, base))) == ["claude-sonnet-5-6"]
    for bad in ("claude-opus-9", [*both, "claude-opus-9"], []):
        with pytest.raises(ValueError, match="price"):
            run.load_config(write(tmp_path, {**base, "model": bad}))


def test_a_refused_key_stops_new_proposals_and_says_why(tmp_path, monkeypatch):
    """#96: once Claude refuses the key, the committed cost reads as the cap, and halted.json records why."""
    import types

    from mevolve.search import claude

    class Base:
        results_dir = str(tmp_path)
        evo_config = types.SimpleNamespace(max_api_costs=40.0)

        def _get_committed_cost(self):
            return 3.0

    runner = run.halting_runner(Base)()
    assert runner._get_committed_cost() == 3.0 and not (tmp_path / "halted.json").exists()
    monkeypatch.setattr(claude, "_halted", "BadRequestError: workspace API usage limits")
    assert runner._get_committed_cost() == 40.0
    assert "usage limits" in json.loads((tmp_path / "halted.json").read_text())["reason"]
