"""Trace baseline, 6 latent variables: leaky traces of the signed choice, choice x reward (fast and slow),
reward and ignores (fast and slow), weighted linearly. No mechanism beyond remembering the history."""
import jax.numpy as jnp

PARAMS = {
    "choice_retention": (0.0, 1.0),
    "reward_retention_fast": (0.0, 1.0),
    "reward_retention_slow": (0.8, 1.0),
    "outcome_retention": (0.0, 1.0),
    "ignore_retention_fast": (0.0, 1.0),
    "ignore_retention_slow": (0.8, 1.0),
    "choice_weight": (-6.0, 6.0),
    "reward_weight_fast": (-6.0, 6.0),
    "reward_weight_slow": (-10.0, 10.0),
    "side_bias": (-3.0, 3.0),
    "ignore_bias": (-8.0, 4.0),
    "outcome_weight": (-6.0, 6.0),
    "ignore_weight_fast": (-2.0, 10.0),
    "ignore_weight_slow": (-10.0, 20.0),
}
N_LATENT = 6
LATENT_NAMES = ("choice_trace", "choice_x_reward_fast", "choice_x_reward_slow", "reward_trace",
                "ignore_fast", "ignore_slow")


def init_latents(p):
    return jnp.zeros(6)


def predict(latents, p):
    side = (p["choice_weight"] * latents[0] + p["reward_weight_fast"] * latents[1]
            + p["reward_weight_slow"] * latents[2] + p["side_bias"])
    ignore = (p["ignore_bias"] + p["outcome_weight"] * latents[3] + p["ignore_weight_fast"] * latents[4]
              + p["ignore_weight_slow"] * latents[5])
    return jnp.array([-side / 2, side / 2, ignore])


def update(latents, choice, reward, p):
    ignored = jnp.where(choice == 2, 1.0, 0.0)
    c = (1.0 - ignored) * (2.0 * choice - 1.0)
    keep = jnp.array([p["choice_retention"], p["reward_retention_fast"], p["reward_retention_slow"],
                      p["outcome_retention"], p["ignore_retention_fast"], p["ignore_retention_slow"]])
    drive = jnp.array([c, c * reward, c * reward, reward, ignored, ignored])
    return keep * latents + (1.0 - keep) * drive
