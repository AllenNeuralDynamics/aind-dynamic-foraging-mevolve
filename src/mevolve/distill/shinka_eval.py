"""The evaluation script Shinka runs for each candidate of a distillation search.

    python shinka_eval.py --program_path P --results_dir R --generation <payload> --validation <payload> \\
        --workers 12 --max_params 14 --max_latent 6 [--repeat_cache DIR]

Same contract as ``mevolve.search.shinka_eval``: ``correct.json`` and ``metrics.json`` in ``results_dir``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
import uuid
from pathlib import Path


def digest() -> str:
    """sha256 of the distillation evaluator's source, part of every cache key."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def cache_key(source: str, generation: Path, validation: Path, max_params: int, max_latent: int) -> str | None:
    from mevolve.search.shinka_eval import code_key

    code = code_key(source)
    data = [(Path(p) / "meta.json").read_text() for p in (generation, validation)]
    return code and hashlib.sha256(json.dumps([code, *data, max_params, max_latent, digest()]).encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    from mevolve.search.shinka_eval import SECRETS, _cached, write_results

    for key in SECRETS:
        os.environ.pop(key, None)
    ap = argparse.ArgumentParser(description="Evaluate one distillation candidate for Shinka")
    ap.add_argument("--program_path", type=Path, required=True)
    ap.add_argument("--results_dir", type=Path, required=True)
    ap.add_argument("--generation", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--max_params", type=int, default=14)
    ap.add_argument("--max_latent", type=int, default=6)
    ap.add_argument("--repeat_cache", type=Path)
    ap.add_argument("--program_origin", type=Path)
    a = ap.parse_args(argv)
    from mevolve.distill.evaluate import evaluate_program
    from mevolve.search.checks import ProgramRejected, check_source

    metrics, error, hit, key = None, None, None, None
    try:
        source = a.program_path.read_text()
        key = cache_key(source, a.generation, a.validation, a.max_params, a.max_latent) if a.repeat_cache else None
        hit = _cached(a.repeat_cache / f"{key}.json") if key else None
        if hit:
            check_source(source, a.max_params, a.max_latent)
            metrics = {**hit["metrics"], "private": {**hit["metrics"]["private"], "repeat_of": hit["program"]}}
        else:
            metrics = evaluate_program(a.program_path, a.generation, a.validation, a.workers, a.max_params, a.max_latent)
    except ProgramRejected as e:
        error = f"rejected by the static checks: {e}"
    except Exception as e:  # noqa: BLE001 - any failure of a candidate is a failed candidate
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    correct = write_results(a.results_dir, metrics, error)
    if correct and key and not hit:
        try:
            a.repeat_cache.mkdir(parents=True, exist_ok=True)
            tmp = a.repeat_cache / f".{key}.{uuid.uuid4().hex}"
            tmp.write_text(json.dumps({"program": str(a.program_origin or a.program_path), "metrics": metrics}, default=float))
            tmp.replace(a.repeat_cache / f"{key}.json")
        except OSError as e:
            print(f"repeat cache: could not store the result ({e})", file=sys.stderr, flush=True)
    print(json.dumps({"correct": correct, "error": error, "combined_score": (metrics or {}).get("combined_score")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
