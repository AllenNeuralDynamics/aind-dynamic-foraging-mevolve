"""What ``mevolve.search.run`` needs to run a distillation search (config ``"evaluator": "distill"``)."""
from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "shinka_eval.py"


def template() -> str:
    from mevolve.search.seeds import wrap

    return wrap((HERE / "programs" / "template.py").read_text())


def eval_args(config: dict) -> dict:
    return {k: config[k] for k in ("generation", "validation", "workers", "max_params", "max_latent")}


def task_message(config: dict) -> str:
    from .payload import LEVELS
    from .prompt import task_message as text

    meta = json.loads((Path(config["validation"]) / "meta.json").read_text())
    return text(config["library_in_prompt"], config["max_params"], config["max_latent"], config["score_noise"],
                control=len(meta.get("levels", LEVELS)) == 1, hints=config["hints"], blind=meta.get("blind", False))


def seed_metrics(name: str, code: str, config: dict) -> dict:
    """A seed's evaluation on this node, cached by code, payloads, limits and evaluator source."""
    from mevolve.search.checks import check_source

    from .evaluate import evaluate_program
    from .shinka_eval import cache_key

    generation, validation = Path(config["generation"]), Path(config["validation"])
    key = cache_key(code, generation, validation, config["max_params"], config["max_latent"])
    cache = Path(config["seed_cache"]) / f"{name}_{key[:16]}.json" if config["seed_cache"] else None
    if cache and cache.exists():
        check_source(code, config["max_params"], config["max_latent"])
        return json.loads(cache.read_text())
    path = Path(config["results_dir"]) / "seeds" / f"{name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code)
    metrics = evaluate_program(path, generation, validation, max(1, len(os.sched_getaffinity(0)) // 2),
                               config["max_params"], config["max_latent"])
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(metrics, default=float) + "\n")
    return metrics
