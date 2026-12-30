"""3-way programs: MEvolve's program format with an ignore choice and no session facts.

    PARAMS = {"name": (low, high), ...}
    N_LATENT, LATENT_NAMES
    def init_latents(p): ...                      # -> array (N_LATENT,)
    def predict(latents, p): ...                  # -> logits over [left, right, ignore]
    def update(latents, choice, reward, p): ...   # choice 0 left, 1 right, 2 ignored (reward 0)
"""
from __future__ import annotations

import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

CHOICE = jnp.array([0, 0, 1, 1, 2])           # the 5 outcomes: left -, left +, right -, right +, ignored
REWARD = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0])


@dataclass(frozen=True, eq=False)      # hashed by identity: the compiled functions are cached per program
class Program:
    name: str
    params: dict[str, tuple[float, float]]
    latent_names: tuple[str, ...]
    init_latents: Callable
    predict: Callable
    update: Callable

    @property
    def n_latent(self) -> int:
        return len(self.latent_names)


def load(path: Path | str) -> Program:
    path = Path(path)
    module = types.ModuleType(path.stem)
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    params = {k: (float(lo), float(hi)) for k, (lo, hi) in module.PARAMS.items()}
    return Program(path.stem, params, tuple(module.LATENT_NAMES), module.init_latents, module.predict, module.update)


def check_shapes(prog: Program) -> None:
    """Trace one step: ``init_latents`` and ``update`` return N_LATENT values, ``predict`` returns 3."""
    from mevolve.search.checks import ProgramRejected

    p = {k: jnp.float64((lo + hi) / 2) for k, (lo, hi) in prog.params.items()}

    def step():
        z = jnp.asarray(prog.init_latents(p), jnp.float64)
        return z, jnp.asarray(prog.predict(z, p)), jnp.asarray(prog.update(z, CHOICE[0], REWARD[0], p))
    try:
        z, logits, new = jax.eval_shape(step)
    except Exception as e:
        raise ProgramRejected(f"one step of the program fails: {type(e).__name__}: {e}") from e
    for what, got, want in (("init_latents", z.shape, (prog.n_latent,)), ("update", new.shape, (prog.n_latent,)),
                            ("predict", logits.shape, (3,))):
        if got != want:
            raise ProgramRejected(f"{what} returns shape {got}, not {want}")
