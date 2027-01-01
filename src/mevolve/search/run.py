"""Launch one search: ShinkaEvolve in-process, with MEvolve's shim, seeds and evaluator.

    python -m mevolve.search.run --config run.json

The config (JSON) names the data (freeze, cohorts file, generation and validation cohort names),
the evaluator settings (workers per evaluation, max_em, n_draws), the model and its effort, the
dollar cap, the number of proposals, the seeds (literature names, one per island after the
template's island 0), Shinka's concurrency and migration, W&B, a node-local ``results_dir`` and an
``out_dir`` the results are copied to at the end, and ``embedding_python``: a Python with torch and
transformers to serve code embeddings that are only observed (``embed_server``; the job sets
``HF_HOME`` to a Hugging Face cache holding the model), or null for none. Every key is listed in
``DEFAULTS``.

In order: environment checks; a pricing snapshot with the Claude models, offline (Shinka's bundled
prices stop before Claude 5.x); the embedding server started, if any (``--dry`` checks it); the
literature seeds evaluated (or read from ``seed_cache``) and placed on their islands; the Claude
shim installed; Shinka's runner built and run; then a summary
(islands, cost from the ledger) and the copy to ``out_dir``.

With ``"mode": "simplify"`` (ADR 0006) the same command runs a simplification run: ``seed_programs``
replace the template and the literature seeds (the first is Shinka's initial program on island 0, the
others are placed on islands 1, 2, ...), every one must score at or above ``floor``, a candidate is
correct only at or above it, and ``combined_score`` is minus its Halstead effort.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

WANDB_ENTITY, WANDB_PROJECT = "NeuralDynamics", "dfbfm-mevolve"     # MEvolve ADR 0003, amended 2026-11-03

DEFAULTS = {
    "results_dir": None, "out_dir": None, "freeze": None, "cohorts": None,
    "generation": None, "validation": None, "workers": 16, "max_em": 20, "n_draws": 2048,
    "model": "claude-sonnet-5-6",   # or a list: each proposal is written by one of them, drawn with equal chance
    "effort": "medium", "max_usd": 3.5, "max_tokens": 32000,
    "n_proposals": 10, "seeds": ["Miller-RHG", "Lopez-DoubleTrace", "Lebedeva-PR", "Eckstein-BI"],
    "seed_cache": None, "library_in_prompt": True,
    "library_exclude": [],      # literature programs left out of the prompt (gate 4: the generating program)
    "simulated": None,          # {"generation": path, "validation": path} of mevolve.gate4 subjects, not the freeze
    "max_evaluation_jobs": 3, "max_proposal_jobs": 3, "migration_interval": 10, "migration_rate": 0.1,
    "archive_size": 40, "eval_time": "02:00:00", "patch_types": None,
    "max_patch_resamples": 1, "max_novelty_attempts": 1,   # 1 and 1: no resampling, so not up to 9 calls
    "max_patch_attempts": 2,    # one repair attempt after an edit that does not apply (Han, 2026-11-04): <= 2 calls
    "repeat_cache": True,       # reuse the result of a program whose code repeats an earlier one (#52)
    "max_params": 8, "max_latent": 6,   # program limits (study 40 ADR 0005); a run may set others (#60)
    "eval_launch": "local",     # "local": evaluations on this node; "srun": on any node of the allocation (#59);
                                # "job": each evaluation its own Slurm job, so the search grows with free CPUs (#70)
    "stage_dir": None,          # with "srun" or "job": a directory every node reads, for staged programs and the repeat cache
    "eval_job_args": [],        # with "job": srun options of each evaluation's job (partition, memory per CPU)
    "eval_queue_time": "12:00:00",  # with "job": how long an evaluation may wait in the queue before Shinka gives up
    "embedding_python": None,   # a Python with torch and transformers: code embeddings, observed only (#56)
    "snapshot_minutes": None, "snapshot_dir": None,     # snapshots on shared disk, for --resume (#65)
    "stop_se": None, "stop_window": None,   # stopping rule (#63): stop after stop_window proposals without the
                                            # best rising more than stop_se above its anchor; both or neither
    "evaluator": "likelihood",  # or "distill" (studies 42): programs scored against a frozen GRU; generation and
                                # validation are then payload directories (mevolve.distill.payload)
    "score_noise": 0.05,        # distill: the score difference the prompt calls noise
    "hints": True,              # distill: False takes the two sentences that name a mechanism out of the prompt
    "mode": "search",   # or "simplify" (ADR 0006): rewrite seed_programs to lower Halstead effort above the floor
    "floor": None,      # simplify: the validation score (x100) a correct program must reach
    "seed_programs": [],    # simplify: program files, one island each (the first on island 0); replaces seeds
    "stop_window_simplify": 300,    # simplify: stop after this many proposals without a correct program
                                    # of lower effort than the best so far
    "wandb": None,      # {"group", "name", "mode", "notes"[, "entity", "project"]} or None for no W&B
    "launch": {},       # free-form provenance copied into W&B and the summary (label, note, SHAs)
}


SIMPLIFY_DEFAULTS = {"library_in_prompt": False, "seeds": []}     # a simplify run's defaults that differ


def load_config(path: Path) -> dict:
    given = json.loads(Path(path).read_text())
    config = {**DEFAULTS, **(SIMPLIFY_DEFAULTS if given.get("mode") == "simplify" else {}), **given}
    def expand(key, value):         # e.g. "$TMPDIR/run" for node-local disk, set by the job
        out = os.path.expandvars(value)
        if "$" in out:
            raise ValueError(f"{key} has an unset variable: {value}")
        return out

    if config["evaluator"] not in ("likelihood", "distill"):
        raise ValueError(f"evaluator is {config['evaluator']!r}, not 'likelihood' or 'distill'")
    distill = config["evaluator"] == "distill"
    if distill and (config["mode"] != "search" or config["simulated"] or config["freeze"] or config["cohorts"]):
        raise ValueError("a distill search takes payload directories, not a freeze, cohorts, simulated data or simplify")
    for key in ("results_dir", "out_dir", "seed_cache", "freeze", "cohorts", "embedding_python", "stage_dir",
                "snapshot_dir", *(("generation", "validation") if distill else ())):
        if config[key]:
            config[key] = expand(key, config[key])
    config["seeds"] = [expand("seeds", s) for s in config["seeds"]]      # literature names or program files
    config["seed_programs"] = [expand("seed_programs", s) for s in config["seed_programs"]]
    if config["simulated"]:
        if set(config["simulated"]) != {"generation", "validation"}:
            raise ValueError("simulated needs exactly generation and validation")
        config["simulated"] = {k: expand(f"simulated.{k}", v) for k, v in config["simulated"].items()}
    for section in ("wandb", "launch"):
        if config[section]:
            config[section] = {k: expand(f"{section}.{k}", v) if isinstance(v, str) else v
                               for k, v in config[section].items()}
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    data_keys = (() if config["simulated"] else ("generation", "validation") if distill
                 else ("freeze", "cohorts", "generation", "validation"))
    missing = [k for k in ("results_dir", "out_dir") + data_keys if not config[k]]
    if missing:
        raise ValueError(f"config needs {missing}")
    if (config["snapshot_minutes"] is None) != (config["snapshot_dir"] is None):
        raise ValueError("snapshots need both snapshot_minutes and snapshot_dir, or neither")
    if config["snapshot_minutes"] is not None and not (isinstance(config["snapshot_minutes"], (int, float))
                                                       and not isinstance(config["snapshot_minutes"], bool)
                                                       and math.isfinite(config["snapshot_minutes"])
                                                       and config["snapshot_minutes"] > 0):
        raise ValueError("snapshot_minutes must be a finite number above 0")
    if config["snapshot_dir"] and Path(config["snapshot_dir"]).resolve().is_relative_to(Path(config["out_dir"]).resolve()):
        raise ValueError("snapshot_dir must not be inside out_dir (the archive would hold the database twice)")
    if (config["stop_se"] is None) != (config["stop_window"] is None):
        raise ValueError("the stopping rule needs both stop_se and stop_window, or neither")
    if config["stop_window"] is not None and not (isinstance(config["stop_window"], int) and not isinstance(
            config["stop_window"], bool) and config["stop_window"] >= 1 and config["stop_se"] >= 0):
        raise ValueError("stop_window must be a whole number >= 1 and stop_se >= 0")
    from .claude import PRICES

    unpriced = [m for m in models(config) if m not in PRICES]
    if unpriced or not models(config):      # else every proposal would fail, one by one
        raise ValueError(f"model needs Claude models with a price in claude.PRICES, not {unpriced or config['model']}")
    check_mode(config)
    if config["eval_launch"] not in ("local", "srun", "job"):
        raise ValueError(f"eval_launch is {config['eval_launch']!r}, not 'local', 'srun' or 'job'")
    if config["eval_launch"] in ("srun", "job") and not config["stage_dir"]:
        raise ValueError(f"eval_launch {config['eval_launch']!r} needs a stage_dir every node can read")
    if config["eval_launch"] == "job" and any(sets_time_or_cpus(a) for a in config["eval_job_args"]):
        raise ValueError("eval_job_args must not set the time (eval_time does) or the CPUs (2 x workers do)")
    cpus = os.cpu_count() or 1
    if config["eval_launch"] == "srun":     # each evaluation is one step of 2 x workers CPUs on one node
        step = 2 * config["workers"]
        tasks, per_task = os.environ.get("SLURM_NTASKS"), os.environ.get("SLURM_CPUS_PER_TASK")
        if tasks and per_task:              # slots of the allocation, whatever the nodes' sizes
            if step > int(per_task):
                raise ValueError(f"an evaluation step needs {step} CPUs (2 x workers); a slot has {per_task}")
            if config["max_evaluation_jobs"] > int(tasks):
                raise ValueError(f"{config['max_evaluation_jobs']} evaluation steps exceed the {tasks} slots")
        else:
            nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
            if step > cpus:
                raise ValueError(f"an evaluation step needs {step} CPUs (2 x workers); a node has {cpus}")
            if config["max_evaluation_jobs"] > nodes * (cpus // step):
                raise ValueError(f"{config['max_evaluation_jobs']} evaluation steps of {step} CPUs exceed {nodes} node(s)")
    elif config["eval_launch"] == "local" and config["max_evaluation_jobs"] * config["workers"] > cpus:
        raise ValueError("max_evaluation_jobs x workers exceeds this node's CPUs")
    return config


def models(config: dict) -> list[str]:
    """The Claude models that write the proposals: ``model`` is one name or a list."""
    return [config["model"]] if isinstance(config["model"], str) else list(config["model"])


def check_mode(config: dict) -> None:
    """A simplify run (ADR 0006) needs a finite ``floor`` and ``seed_programs`` (program files with
    distinct names), stops by ``stop_window_simplify``, not the search's rule, and takes no literature
    ``seeds``; a search run takes none of the simplify keys."""
    if config["mode"] not in ("search", "simplify"):
        raise ValueError(f"mode is {config['mode']!r}, not 'search' or 'simplify'")
    if config["mode"] == "search":
        if config["floor"] is not None or config["seed_programs"]:
            raise ValueError("floor and seed_programs are for simplify mode (mode: \"simplify\")")
        return
    floor = config["floor"]
    if not (isinstance(floor, (int, float)) and not isinstance(floor, bool) and math.isfinite(floor)):
        raise ValueError("simplify mode needs a finite floor: the validation score (x100) to keep")
    programs = config["seed_programs"]
    if not programs:
        raise ValueError("simplify mode needs seed_programs: the program files to simplify")
    if not all(p.endswith(".py") for p in programs):
        raise ValueError(f"seed_programs must each be a program file (.py): {programs}")
    if len({Path(p).stem for p in programs}) != len(programs):
        raise ValueError(f"seed_programs need distinct file names (a program is named by its stem): {programs}")
    if config["seeds"]:
        raise ValueError("simplify mode starts from seed_programs, not seeds")
    if config["stop_se"] is not None or config["stop_window"] is not None:
        raise ValueError("simplify mode stops by stop_window_simplify, not stop_se and stop_window")
    w = config["stop_window_simplify"]
    if not (isinstance(w, int) and not isinstance(w, bool) and w >= 1):
        raise ValueError("stop_window_simplify must be a whole number >= 1")


def island_seeds(config: dict) -> list[str]:
    """The seeds ``seeds.place`` puts on islands 1, 2, ...: the literature ``seeds`` of a search, or a
    simplify run's ``seed_programs`` after the first, which is Shinka's initial program on island 0."""
    return config["seed_programs"][1:] if config["mode"] == "simplify" else config["seeds"]


def initial_program(config: dict) -> str:
    """Shinka's initial program, on island 0: the template, or a simplify run's first seed program."""
    from .seeds import TEMPLATE, seed_name_and_source

    if config["evaluator"] == "distill":
        from mevolve.distill import search as distill

        return distill.template()
    return seed_name_and_source(config["seed_programs"][0])[1] if config["mode"] == "simplify" else TEMPLATE


def seed_effort(config: dict) -> float:
    """A simplify run's reference effort, shown beside each program's: the lowest Halstead effort among
    its seed programs, the effort its first correct proposals must beat."""
    from .seeds import seed_name_and_source
    from .simplify import halstead_effort

    return min(halstead_effort(seed_name_and_source(p)[1]) for p in config["seed_programs"])


def stop_rule(config: dict) -> tuple[float, int] | None:
    """(se, window) of the stopping rule, or None. A simplify run's ``combined_score`` is minus the effort
    of a correct program, so the search's rule with se = 0 stops it after ``stop_window_simplify``
    proposals without a correct program of lower effort than the best so far (ADR 0006)."""
    if config["mode"] == "simplify":
        return 0.0, int(config["stop_window_simplify"])
    return None if config["stop_window"] is None else (float(config["stop_se"]), int(config["stop_window"]))


def write_pricing_snapshot(results_dir: Path) -> Path:
    """Shinka's bundled prices plus the Claude models in ``claude.PRICES`` (per token)."""
    from shinka.pricing.catalog import CatalogSnapshot, ModelPrice, PricingCatalog, write_run_pricing_snapshot
    from shinka.pricing.normalization import load_bundled_entries

    from .claude import PRICES

    ours = tuple(ModelPrice(model_name=m, api_model_name=m, provider="anthropic", kind="llm",
                            input_price=p[0] / 1e6, output_price=p[1] / 1e6) for m, p in PRICES.items())
    entries = tuple(e for e in load_bundled_entries()
                    if not (e.provider == "anthropic" and e.api_model_name in PRICES)) + ours
    digest = hashlib.sha256(json.dumps([m for m in PRICES], sort_keys=True).encode()).hexdigest()
    snapshot = CatalogSnapshot(PricingCatalog(entries), "bundled", None, None, digest, False)
    return write_run_pricing_snapshot(snapshot, results_dir)


def evaluator_digest() -> str:
    """sha256 over MEvolve's evaluator source (every module outside ``search``), so cached seed
    scores are recomputed whenever the fitter, scoring or ``program_score`` changes."""
    import mevolve

    root = Path(mevolve.__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        h.update(path.name.encode() + path.read_bytes())
    return h.hexdigest()


def seed_metrics(name: str, code: str, config: dict) -> dict:
    """A literature seed's evaluation, cached by code, data, cohorts, evaluator source and settings."""
    if config["evaluator"] == "distill":
        from mevolve.distill import search as distill

        return distill.seed_metrics(name, code, config)
    from .shinka_eval import evaluate_program

    if config["simulated"]:     # the subjects are the two files' exact bytes
        data = [hashlib.sha256(Path(config["simulated"][k]).read_bytes()).hexdigest() for k in ("generation", "validation")]
    else:
        data = [Path(config["cohorts"]).read_text(), config["generation"], config["validation"],
                (Path(config["freeze"]) / "manifest.json").read_text()]
    key = hashlib.sha256(json.dumps([code, *data, config["max_em"], config["n_draws"],
                                     evaluator_digest()]).encode()).hexdigest()[:16]
    cache = Path(config["seed_cache"]) / f"{name}_{key}.json" if config["seed_cache"] else None
    if cache and cache.exists():
        from .checks import check_source

        check_source(code, config["max_params"], config["max_latent"])   # a hit is held to this run's limits
        return json.loads(cache.read_text())
    path = Path(config["results_dir"]) / "seeds" / f"{name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code)
    sim = config["simulated"]
    metrics = evaluate_program(path, config["freeze"] and Path(config["freeze"]), config["cohorts"] and Path(config["cohorts"]),
                               config["generation"], config["validation"],
                               min(config["max_evaluation_jobs"] * config["workers"], max(1, len(os.sched_getaffinity(0)) // 2)),
                               config["max_em"], config["n_draws"],      # seeds run here: one worker per core this task has
                               (Path(sim["generation"]), Path(sim["validation"])) if sim else None,
                               config["max_params"], config["max_latent"])
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(metrics, default=float) + "\n")
    return metrics


def build_runner(config: dict, task_message: str, embedding_model: str | None = None):
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    from . import shinka_eval

    results_dir = Path(config["results_dir"])
    init_path = results_dir / "initial.py"
    init_path.write_text(initial_program(config))
    wandb = config["wandb"] or {}
    evo = EvolutionConfig(
        task_sys_msg=task_message, num_generations=config["n_proposals"] + 1, language="python",
        llm_models=models(config), llm_dynamic_selection=None,      # several models: one drawn at random per proposal
        llm_kwargs={"temperatures": [1.0], "max_tokens": config["max_tokens"]},
        meta_llm_models=None, novelty_llm_models=None,      # no novelty judge: embeddings are only observed
        embedding_model=embedding_model,
        init_program_path=str(init_path), results_dir=str(results_dir), use_text_feedback=True,
        **({"patch_types": config["patch_types"], "patch_type_probs": [1 / len(config["patch_types"])] * len(config["patch_types"])}
           if config["patch_types"] else {}),
        max_api_costs=config["max_usd"], max_patch_resamples=config["max_patch_resamples"],
        max_novelty_attempts=config["max_novelty_attempts"], max_patch_attempts=config["max_patch_attempts"],
        enable_wandb_logging=bool(wandb), wandb_project=wandb.get("project", WANDB_PROJECT),
        wandb_entity=wandb.get("entity", WANDB_ENTITY), wandb_group=wandb.get("group"), wandb_name=wandb.get("name"),
        wandb_mode=wandb.get("mode"), wandb_notes=wandb.get("notes"), wandb_tags=["mevolve"],
        wandb_config={"mevolve": {k: v for k, v in config.items() if k != "wandb"}},
    )
    srun = config["eval_launch"] in ("srun", "job")
    own_job = config["eval_launch"] == "job"
    repeat_cache = (Path(config["stage_dir"]) if srun else results_dir) / "repeat_cache"
    job_args = [*config["eval_job_args"], f"--time={config['eval_time']}"] if own_job else None
    cached = {"repeat_cache": str(repeat_cache)} if config["repeat_cache"] else {}
    if config["evaluator"] == "distill":
        from mevolve.distill import search as distill
    job = LocalJobConfig(
        eval_program_path=str(distill.SCRIPT if config["evaluator"] == "distill" else Path(shinka_eval.__file__).resolve()),
        python_executable=(srun_python(results_dir, Path(config["stage_dir"]), config["workers"], job_args)
                           if srun else sys.executable),
        numeric_threads_per_job=1,      # Slurm limits an evaluation job's run; Shinka's clock also counts the queue
        time=add_times(config["eval_time"], config["eval_queue_time"]) if own_job else config["eval_time"],
        extra_cmd_args={**distill.eval_args(config), **cached} if config["evaluator"] == "distill" else
                       {**({"simulated_generation": config["simulated"]["generation"],
                            "simulated_validation": config["simulated"]["validation"]} if config["simulated"] else
                           {"freeze": str(config["freeze"]), "cohorts": str(config["cohorts"]),
                            "generation": config["generation"], "validation": config["validation"]}),
                        "workers": config["workers"], "max_em": config["max_em"], "n_draws": config["n_draws"],
                        **cached,
                        "max_params": config["max_params"], "max_latent": config["max_latent"],
                        **({"floor": config["floor"], "seed_effort": seed_effort(config)}
                           if config["mode"] == "simplify" else {})})
    db = DatabaseConfig(num_islands=1 + len(island_seeds(config)), archive_size=config["archive_size"],
                        migration_interval=config["migration_interval"], migration_rate=config["migration_rate"])
    rule = stop_rule(config)
    runner_class = halting_runner(ShinkaEvolveRunner if rule is None else stopping_runner(ShinkaEvolveRunner))
    if config["mode"] == "simplify":
        runner_class = simplify_runner(runner_class)
    runner = runner_class(evo, job, db, max_evaluation_jobs=config["max_evaluation_jobs"],
                          max_proposal_jobs=config["max_proposal_jobs"], max_db_workers=2)
    if rule is not None:
        runner.stop_rule = (results_dir, *rule)
    return runner, db


STOP_CHECK_SECONDS = 30


def stopping_runner(base):
    """Shinka's runner with the stopping rule (#63). Once the rule is met, the money committed reads as the
    dollar cap, so Shinka takes the path of its own cap: no new proposals, running evaluations and Claude
    calls finish and are recorded, then the run ends. ``stop_rule.json`` says it was the rule."""
    from . import stopping

    class StoppingRunner(base):
        stop_rule = None            # (results_dir, se, window)
        _stopped = None
        _checked = 0.0

        def _get_committed_cost(self) -> float:
            cost = super()._get_committed_cost()
            return max(cost, self.evo_config.max_api_costs) if self._stop_rule_met(cost) else cost

        def _stop_rule_met(self, cost: float) -> bool:
            if self._stopped is not None or self.stop_rule is None:
                return self._stopped is not None
            if getattr(self, "cost_limit_reached", False) or cost >= self.evo_config.max_api_costs:
                return False            # the dollar cap ended the run first: the rule is not its cause
            if self._get_completed_job_work_count() > 0 or getattr(self, "failed_jobs_for_retry", None):
                return False            # finished work not yet in the database could be a rise: check later
            if time.monotonic() - self._checked < STOP_CHECK_SECONDS:
                return False
            self._checked = time.monotonic()
            results_dir, se, window = self.stop_rule
            try:
                state = stopping.from_database(results_dir / "programs.sqlite", se, window)
            except sqlite3.Error as e:         # a busy database: try again at the next check, never stop the run
                print(f"stopping rule not checked: {e}", flush=True)
                return False
            if state["met"]:
                self._stopped = {**state, "met_at": time.time()}
                (results_dir / "stop_rule.json").write_text(json.dumps(self._stopped, indent=1) + "\n")
                print(f"stopping rule met: {state['since_rise']} proposals without a rise above "
                      f"{state['anchor']:.4f} + {se}; running work finishes, no new proposals", flush=True)
            return self._stopped is not None

    return StoppingRunner


def halting_runner(base):
    """Shinka's runner that stops proposing once Claude refuses the key (#96: a usage limit, bad credentials).
    Like the stopping rule, the money committed then reads as the dollar cap: running evaluations finish,
    then the run ends. ``halted.json`` records the refusal, so the run is not mistaken for a plateau."""
    from . import claude

    class HaltingRunner(base):
        _halt_recorded = False

        def _get_committed_cost(self) -> float:
            cost = super()._get_committed_cost()
            reason = claude.halted()
            if reason is None:
                return cost
            if not self._halt_recorded:
                self._halt_recorded = True
                (Path(self.results_dir) / "halted.json").write_text(
                    json.dumps({"reason": reason, "at": time.time()}, indent=1) + "\n")
                print(f"Claude refused the key ({reason}); running work finishes, no new proposals", flush=True)
            return max(cost, self.evo_config.max_api_costs)

    return HaltingRunner


def simplify_runner(base):
    """Shinka's runner for a simplification run: after Shinka scores the first seed program again as its
    initial program, the run stops unless that program is correct. If the evaluation raised, Shinka would
    record it as correct with score 0.0, above every program's -effort, and the stopping rule's anchor
    could never be beaten."""
    class SimplifyRunner(base):
        async def _setup_initial_program(self, code: str):
            await super()._setup_initial_program(code)
            con = sqlite3.connect(f"file:{Path(self.results_dir) / 'programs.sqlite'}?mode=ro", uri=True, timeout=30)
            try:
                bad = con.execute("SELECT COUNT(*) FROM programs WHERE generation = 0 AND (NOT correct OR "
                                  "json_extract(metadata, '$.evaluation_failed'))").fetchone()[0]
            finally:
                con.close()
            if bad:
                raise RuntimeError("the first seed program, Shinka's initial program, failed or fell below the floor "
                                   "when Shinka scored it again; see gen_0/results")

    return SimplifyRunner


def srun_python(results_dir: Path, stage_dir: Path, workers: int, job_args: list[str] | None = None) -> str:
    """The executable Shinka starts for each evaluation in "srun" mode: ``srun_eval`` on this node, which
    stages the program and runs the evaluation on a free node with 2 x ``workers`` CPUs; with ``job_args``
    ("job" mode), as its own Slurm job with those srun options."""
    import shlex

    path = results_dir / "srun_python"
    py = shlex.quote(sys.executable)
    own = f"--job-args={shlex.quote(shlex.join(job_args))} " if job_args is not None else ""   # '=': a value
                                                                    # starting with '-' is not read as an option
    path.write_text(f"#!/bin/sh\nexec {py} -m mevolve.search.srun_eval --stage-dir {shlex.quote(str(stage_dir))} "
                    f"--cpus {2 * workers} {own}-- {py} \"$@\"\n")
    path.chmod(0o755)
    return str(path)


def sets_time_or_cpus(arg: str) -> bool:
    """Whether an srun option may set the time limit or the CPUs per task: long forms and their abbreviations
    (``--time``, ``--ti``, ``--cpus-per-task``, ``--cpus-per-t``), and any short-option group holding ``t`` or
    ``c`` (``-t60``, ``-c8``, ``-vc8``). A short group is refused whole, so pass other options in long form."""
    key = arg.split("=")[0]
    if key.startswith("--"):
        return len(key) > 3 and ("--time".startswith(key) or "--cpus-per-task".startswith(key))
    return key.startswith("-") and any(ch in "tc" for ch in key[1:])


def add_times(a: str, b: str) -> str:
    """The sum of two ``hh:mm:ss`` times, as ``hh:mm:ss`` (hours may pass 24)."""
    s = sum(int(h) * 3600 + int(m) * 60 + int(x) for h, m, x in (a.split(":"), b.split(":")))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def summarize(config: dict, started: float) -> dict:
    from .seeds import islands_summary

    results_dir = Path(config["results_dir"])
    ledger = results_dir / "ledger.jsonl"
    calls = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    islands = islands_summary(results_dir)
    summary = {
        "config": config, "seconds": time.time() - started,
        "calls": len(calls), "cost_usd": sum(c["cost"] for c in calls),
        "stop_reasons": {r: sum(c.get("stop_reason") == r for c in calls)
                         for r in sorted({str(c.get("stop_reason")) for c in calls})},
        "errors": [c["error"] for c in calls if "error" in c],
        "cache_read_tokens": sum(c.get("cache_read_input_tokens", 0) for c in calls),
        "cache_write_tokens": sum(c.get("cache_creation_input_tokens", 0) for c in calls),
        "stop_rule": json.loads((results_dir / "stop_rule.json").read_text())
                     if (results_dir / "stop_rule.json").exists() else None,
        "halted": json.loads((results_dir / "halted.json").read_text())
                  if (results_dir / "halted.json").exists() else None,
        "islands": {i: {"programs": len(p), "seeds": [x["seed"] for x in p if x["seed"]],
                        "best": max((x["score"] for x in p if x["correct"]), default=None)}
                    for i, p in sorted(islands.items())},
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def install_fake_llm(ledger: Path) -> None:
    """Replace Claude with a canned reply: the parent program with every bound widened by 10%,
    as a full rewrite. Exercises Shinka's loop, the evaluator and the islands at no cost."""
    import re

    import shinka.llm.query as shinka_query
    from shinka.llm.providers.result import QueryResult

    from .claude import _record

    def widen(match):
        lo, hi = float(match.group(1)), float(match.group(2))
        pad = 0.05 * (hi - lo)
        return f"({lo - pad if lo != 0 else lo:.4g}, {hi + pad:.4g})"

    async def fake(client, model, msg, system_msg, msg_history, output_model, model_posteriors=None, **kwargs):
        blocks = re.findall(r"```python\n(.*?)```", msg, re.S)    # inspirations first, the parent last
        code = re.sub(r"\((-?[0-9.]+), (-?[0-9.]+)\)", widen, blocks[-1]) if blocks else ""
        content = f"<NAME>widened_bounds</NAME>\n<DESCRIPTION>Fake: bounds widened.</DESCRIPTION>\n<CODE>\n```python\n{code}```\n</CODE>"
        _record(ledger, {"time": time.time(), "model": "fake", "stop_reason": "end_turn", "cost": 0.0})
        return QueryResult(content=content, msg=msg, system_msg=system_msg,
                           new_msg_history=msg_history + [{"role": "assistant", "content": content}],
                           model_name=model, kwargs={}, input_tokens=0, output_tokens=0, cost=0.0)

    shinka_query.query_anthropic_async = fake


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one MEvolve search on ShinkaEvolve")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry", action="store_true", help="evaluate and place the seeds, build the runner, stop")
    parser.add_argument("--resume", action="store_true",
                        help="continue a run from its snapshot_dir in a fresh results_dir (#65)")
    parser.add_argument("--fake-llm", action="store_true",
                        help="a $0 rehearsal: canned full rewrites instead of Claude (use patch_types [\"full\"])")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.resume and not config["snapshot_dir"]:
        sys.exit("--resume needs the run's snapshot_dir")
    if args.resume and config["wandb"]:
        config["wandb"] = {**config["wandb"], "name": f"{config['wandb'].get('name') or 'run'}-resumed"}
    if args.fake_llm or args.dry:       # neither calls Claude, but Shinka's runner checks the variable exists
        os.environ.setdefault("ANTHROPIC_API_KEY", "fake")
    if not args.dry and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set (export it from ~/.config/mevolve/ in the job)")
    for env in (Path.cwd() / ".env",):
        if env.exists():
            sys.exit(f"{env} exists; Shinka would load it over the job's keys")
    os.environ["SHINKA_PRICING_MODE"] = "offline"
    os.environ["SHINKA_LLM_BACKOFF_MAX_TRIES"] = "2"
    started = time.time()
    results_dir = Path(config["results_dir"])
    if results_dir.exists() and any(results_dir.iterdir()):
        sys.exit(f"{results_dir} is not empty; a run starts in a fresh directory")
    results_dir.mkdir(parents=True, exist_ok=True)
    from . import claude, prompt, seeds, snapshot
    from .checks import ProgramRejected

    if args.resume:
        restored = snapshot.restore(Path(config["snapshot_dir"]), results_dir)
        if restored["max_generation"] == 0:     # no proposal yet: Shinka would score the template again
            print("the snapshot holds no proposal yet: starting afresh, keeping its ledger", flush=True)
            for f in results_dir.iterdir():     # the ledger stays: its calls were paid for
                if f.name != "ledger.jsonl":
                    shutil.rmtree(f) if f.is_dir() else f.unlink()
            args.resume = False
        else:
            print(f"resumed from {config['snapshot_dir']}: {restored['programs']} programs", flush=True)
    (results_dir / "run_config.json").write_text(json.dumps(config, indent=1) + "\n")
    signal.signal(signal.SIGTERM, _terminate)       # the time limit or scancel: a last snapshot, then the end of run

    write_pricing_snapshot(results_dir)
    simplifying = config["mode"] == "simplify"
    if config["evaluator"] == "distill":
        from mevolve.distill import search as distill
    task_message = distill.task_message(config) if config["evaluator"] == "distill" else prompt.task_message(config["library_in_prompt"], tuple(config["library_exclude"]),
                                       config["max_params"], config["max_latent"],
                                       config["floor"] if simplifying else None)
    with embedding_server(config["embedding_python"]) as embedding_model:     # first: a bad setup fails before any fit
        placed = []
        # placed before a resume; a simplify run also scores its first program (Shinka's initial program,
        # scored again by the runner on island 0), so a program below the floor stops the run before any call
        to_score = [] if args.resume else config["seed_programs"] if simplifying else config["seeds"]
        for island, seed in enumerate(to_score, start=0 if simplifying else 1):
            name, code = seeds.seed_name_and_source(seed)
            try:
                metrics = seed_metrics(name, code, config)
            except ProgramRejected as e:
                if not simplifying:
                    raise
                sys.exit(f"seed program {name} is rejected ({e}); set max_params and max_latent to the search's")
            if simplifying:
                from .simplify import apply_floor
                metrics, below = apply_floor(metrics, code, config["floor"], seed_effort(config))
                if below or not math.isfinite(metrics["combined_score"]):
                    sys.exit(f"seed program {name}: {below or 'not scored'}; a simplify run starts above its floor")
            print(f"seed {name} on island {island}: {metrics['combined_score']:.3f}", flush=True)
            if island:
                placed.append({"name": name, "code": code, "island": island, "metrics": metrics})
        claude.install(claude.Settings(ledger=results_dir / "ledger.jsonl", effort=config["effort"],
                                       max_usd=config["max_usd"], max_tokens=config["max_tokens"],
                                       cache_prefix=task_message))
        if args.fake_llm:
            install_fake_llm(results_dir / "ledger.jsonl")
        seeds.install_island_patch()
        from shinka.database import DatabaseConfig
        run_failed, snapshots = True, None
        try:
            if not args.resume:
                seeds.place(results_dir, DatabaseConfig(num_islands=1 + len(island_seeds(config))), placed, embedding_model)
            runner, _ = build_runner(config, task_message, embedding_model)
            if config["snapshot_minutes"] and not args.dry:
                snapshots = snapshot.Snapshotter(results_dir, Path(config["snapshot_dir"]), config["snapshot_minutes"]).start()
                _AT_TERM.append(snapshots.take_now)
            if not args.dry:
                runner.run()
            summary = summarize(config, started)
            from .report import write_run_files
            write_run_files(results_dir)          # proposals.csv and run_report.md
            print(json.dumps({k: summary[k] for k in ("calls", "cost_usd", "stop_reasons", "islands")}, default=str),
                  flush=True)
            run_failed = False
        finally:        # results_dir is node-local: keep the database, logs and ledger even if the run failed
            signal.signal(signal.SIGTERM, signal.SIG_IGN)     # a late SIGTERM must not cut the cleanup short
            if snapshots:
                snapshots.final()
            end_of_run(config, results_dir, run_failed, args.dry)
    return 0


_AT_TERM: list = []     # run first at SIGTERM, before the search unwinds (Slurm kills it soon after)


_TERMINATING: list = []


def _terminate(signum, frame):
    if _TERMINATING:            # a repeated signal: the first one's snapshot and unwinding are under way
        return
    _TERMINATING.append(signum)
    for action in _AT_TERM:
        action()
    raise KeyboardInterrupt(f"signal {signum}")      # unwinds through main's finally: snapshot, copy, archive


@contextlib.contextmanager
def embedding_server(python: str | None):
    """Shinka's ``embedding_model`` while the block runs: None without ``python``, else the address of
    ``embed_server`` run by that Python on 127.0.0.1, stopped when the block ends."""
    if not python:
        yield None
        return
    from .embed_server import MODEL

    src = str(Path(__file__).resolve().parents[2])      # this MEvolve, importable by the other Python
    env = {**os.environ, "HF_HUB_OFFLINE": "1",
           "PYTHONPATH": os.pathsep.join(p for p in (src, os.environ.get("PYTHONPATH")) if p)}
    proc = subprocess.Popen([python, "-m", "mevolve.search.embed_server"], stdout=subprocess.PIPE, text=True, env=env)
    try:
        line = proc.stdout.readline()       # "port <n>" once the model is loaded; "" if the server died
        if not line.startswith("port "):
            raise RuntimeError(f"the embedding server did not start (exit code {proc.wait()}); see the log above")
        print(f"embedding server: {MODEL} on 127.0.0.1:{line.split()[1]}", flush=True)
        yield f"local/{MODEL}@http://127.0.0.1:{int(line.split()[1])}/v1"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def end_of_run(config: dict, results_dir: Path, run_failed: bool, dry: bool) -> None:
    """Copy the results to ``out_dir`` and archive them as a W&B artifact (#54), after a failed run too."""
    if config["out_dir"]:
        from .archive import archive_run
        try:
            kept = keep_outputs(results_dir, Path(config["out_dir"]), run_failed)
        except OSError:     # a good run whose copy failed: archive the original before the job fails
            archive_run(config, results_dir, dry)
            raise
        archive_run(config, Path(config["out_dir"]) if kept else results_dir, dry)     # a partial copy: the original


def keep_outputs(results_dir: Path, out_dir: Path, run_failed: bool) -> bool:
    """Copy the node-local results to ``out_dir``. A failed copy after a good run is the job's
    failure (the database and ledger would be lost at cleanup), so it raises; after a failed run it
    is only printed, so the run's own error is the one reported, and it returns False."""
    try:
        shutil.copytree(results_dir, out_dir, dirs_exist_ok=True)
    except OSError as e:
        print(f"copy to {out_dir} failed: {e}", file=sys.stderr, flush=True)
        if not run_failed:
            raise
        return False
    return True


if __name__ == "__main__":
    sys.exit(main())
