"""Q-learning for three responses: separate learning rates after reward and no reward, forgetting of the
unchosen side and of both sides on ignored trials, a choice kernel; engagement falls with a disengagement
trace and rises with the total value on offer."""
import jax
import jax.numpy as jnp

PARAMS = {
    "learn_rate_rewarded": (0.0, 1.0),
    "learn_rate_unrewarded": (0.0, 1.0),
    "forget_rate": (0.0, 1.0),
    "inverse_temperature": (0.0, 20.0),
    "kernel_step": (0.0, 1.0),
    "kernel_weight": (-6.0, 6.0),
    "side_bias": (-3.0, 3.0),
    "ignore_bias": (-8.0, 6.0),
    "value_engagement": (-6.0, 10.0),
    "disengagement_weight": (0.0, 12.0),
    "disengagement_retention": (0.0, 1.0),
}
N_LATENT = 4
LATENT_NAMES = ("q_left", "q_right", "choice_kernel", "disengagement")


def init_latents(p):
    return jnp.zeros(4)


def predict(latents, p):
    side = (p["inverse_temperature"] * (latents[1] - latents[0]) + p["kernel_weight"] * latents[2]
            + p["side_bias"])
    ignore = (p["ignore_bias"] - p["value_engagement"] * (latents[0] + latents[1])
              + p["disengagement_weight"] * latents[3])
    return jnp.array([-side / 2, side / 2, ignore])


def update(latents, choice, reward, p):
    q, kernel, tired = latents[:2], latents[2], latents[3]
    ignored = jnp.where(choice == 2, 1.0, 0.0)
    chosen = jnp.array([choice == 0, choice == 1])          # neither side on an ignored trial
    rate = jnp.where(reward > 0, p["learn_rate_rewarded"], p["learn_rate_unrewarded"])
    q = jnp.where(chosen, q + rate * (reward - q), (1.0 - p["forget_rate"]) * q)
    c = (1.0 - ignored) * (2.0 * choice - 1.0)
    kernel = kernel + p["kernel_step"] * (c - kernel)
    tired = p["disengagement_retention"] * tired + (1.0 - p["disengagement_retention"]) * ignored
    return jnp.array([q[0], q[1], kernel, tired])
