"""Template: a side bias, a pull to repeat the last side, and a fixed tendency to ignore; no learning."""
import jax.numpy as jnp

PARAMS = {
    "side_bias": (-3.0, 3.0),          # a fixed preference for the right side, in logits
    "stickiness": (-4.0, 4.0),         # a pull towards the last chosen side, in logits
    "ignore_bias": (-8.0, 4.0),        # the baseline log-odds of ignoring a trial
    "ignore_persistence": (-2.0, 8.0),  # extra log-odds of ignoring right after an ignored trial
}
N_LATENT = 2
LATENT_NAMES = ("last_side", "just_ignored")    # last side: +1 right, -1 left, 0 at the start


def init_latents(p):
    return jnp.zeros(2)


def predict(latents, p):
    side = p["side_bias"] + p["stickiness"] * latents[0]
    ignore = p["ignore_bias"] + p["ignore_persistence"] * latents[1]
    return jnp.array([-side / 2, side / 2, ignore])


def update(latents, choice, reward, p):
    ignored = choice == 2
    side = jnp.where(ignored, latents[0], 2.0 * choice - 1.0)
    return jnp.array([side, jnp.where(ignored, 1.0, 0.0)])
