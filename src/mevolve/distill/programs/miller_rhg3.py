"""Miller-RHG for three responses: reward-seeking, habit and gambler's-fallacy traces choose the side; a
disengagement trace of recent ignores, and recent reward, set how likely the mouse is to ignore."""
import jax
import jax.numpy as jnp

PARAMS = {
    "reward_weight": (-6.0, 6.0),
    "habit_weight": (-6.0, 6.0),
    "gambler_fallacy_weight": (-6.0, 6.0),
    "reward_retention": (0.0, 1.0),
    "habit_retention": (0.0, 1.0),
    "gambler_fallacy_retention": (0.0, 1.0),
    "choice_bias": (-3.0, 3.0),
    "ignore_bias": (-8.0, 4.0),
    "disengagement_weight": (0.0, 12.0),
    "disengagement_retention": (0.0, 1.0),
    "recent_reward_weight": (-6.0, 6.0),
    "recent_reward_retention": (0.0, 1.0),
}
N_LATENT = 5
LATENT_NAMES = ("reward_seeking", "habit", "gambler_fallacy", "disengagement", "recent_reward")


def init_latents(p):
    return jnp.zeros(5)


def predict(latents, p):
    side = (p["reward_weight"] * latents[0] + p["habit_weight"] * latents[1]
            + p["gambler_fallacy_weight"] * latents[2] + p["choice_bias"])
    ignore = (p["ignore_bias"] + p["disengagement_weight"] * latents[3]
              - p["recent_reward_weight"] * latents[4])
    return jnp.array([-side / 2, side / 2, ignore])


def update(latents, choice, reward, p):
    engaged = jnp.where(choice == 2, 0.0, 1.0)
    signed_choice = engaged * (2.0 * choice - 1.0)          # 0 on an ignored trial: the traces only leak
    signed_feedback = 2.0 * reward - 1.0
    keep = jnp.array([p["reward_retention"], p["habit_retention"], p["gambler_fallacy_retention"],
                      p["disengagement_retention"], p["recent_reward_retention"]])
    drive = jnp.array([signed_feedback * signed_choice, signed_choice,
                       signed_choice - signed_feedback * signed_choice, 1.0 - engaged, reward])
    return keep * latents + (1.0 - keep) * drive
