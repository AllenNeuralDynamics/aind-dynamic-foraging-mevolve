"""Study 50's distilled value coordinate, for three responses: a value v relaxes to a target set by the
outcome and by whether the mouse stayed or switched; a memory of unrewarded choices pushes away from that
side; a disengagement trace sets how likely the mouse is to ignore."""
import jax.numpy as jnp

PARAMS = {
    "stay_retention": (0.0, 1.0),
    "switch_retention": (0.0, 1.0),
    "target_rewarded_stay": (0.0, 6.0),
    "target_unrewarded_stay": (-3.0, 6.0),
    "target_switch": (-3.0, 6.0),
    "ignored_retention": (0.0, 1.0),
    "loss_retention": (0.0, 1.0),
    "loss_weight": (-6.0, 6.0),
    "side_bias": (-3.0, 3.0),
    "ignore_bias": (-8.0, 4.0),
    "disengagement_weight": (0.0, 12.0),
    "disengagement_retention": (0.0, 1.0),
}
N_LATENT = 4
LATENT_NAMES = ("value", "last_side", "loss_memory", "disengagement")


def init_latents(p):
    return jnp.zeros(4)


def predict(latents, p):
    side = latents[0] + p["loss_weight"] * latents[2] + p["side_bias"]
    ignore = p["ignore_bias"] + p["disengagement_weight"] * latents[3]
    return jnp.array([-side / 2, side / 2, ignore])


def update(latents, choice, reward, p):
    v, last, loss, tired = latents[0], latents[1], latents[2], latents[3]
    ignored = choice == 2
    c = 2.0 * choice - 1.0
    stay = c == last
    target = c * jnp.where(stay, jnp.where(reward > 0, p["target_rewarded_stay"], p["target_unrewarded_stay"]),
                           p["target_switch"])
    keep = jnp.where(stay, p["stay_retention"], p["switch_retention"])
    v = jnp.where(ignored, p["ignored_retention"] * v, target + keep * (v - target))
    loss = p["loss_retention"] * loss + jnp.where(ignored, 0.0, (1.0 - p["loss_retention"]) * c * (1.0 - reward))
    tired = p["disengagement_retention"] * tired + (1.0 - p["disengagement_retention"]) * jnp.where(ignored, 1.0, 0.0)
    return jnp.array([v, jnp.where(ignored, last, c), loss, tired])
