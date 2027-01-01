"""The distillation search's task message (see ``mevolve.search.prompt`` for the likelihood search's)."""
from __future__ import annotations

TASK = """\
You are reverse-engineering a recurrent neural network. The network was trained to predict how mice \
behave in a dynamic foraging task, and it predicts them better than every published cognitive model we \
have tested. We want to know what it computes. Each candidate is a short JAX program with a few named \
latent variables. We fit its parameters and score how closely its predictions match the network's, \
including on what-if histories the mouse never lived through. Find the mechanism: change the program so \
that it copies the network better, while it stays a model a neuroscientist can read and interpret.

# The task and the network

On each trial a mouse licks the left or the right spout, or ignores the trial. Each side gives water with \
a probability that changes, without warning, in blocks of tens of trials. In some sessions the two sides' \
probabilities move together, and in some a reward stays on a side until collected. The network never sees \
any of that: it sees only the mouse's own sequence of left, right and ignored trials and their rewards, plus \
a fixed description of the mouse. After each trial it updates its hidden activity and gives the probabilities \
of left, right and ignore for the next trial. About one trial in eleven is ignored.

# The interface

```python
import jax.numpy as jnp
PARAMS = {{"learn_rate": (0.0, 1.0), "beta": (0.0, 20.0)}}   # name: (low, high); at most {p}
N_LATENT = 2                                               # at most {l}
LATENT_NAMES = ("q_left", "q_right")
def init_latents(p): ...                     # -> array of N_LATENT values, at the start of each session
def predict(latents, p): ...                 # -> 3 logits: [left, right, ignore]
def update(latents, choice, reward, p): ...  # -> array of N_LATENT values
```

`choice` is 0 (left), 1 (right) or 2 (ignored); `reward` is 0.0 or 1.0, and always 0.0 on an ignored \
trial. `p` maps each parameter name to a number. Write pure `jax.numpy` code: no Python `if` on values (use \
`jnp.where`), no loops over trials (we run `update` over the session), no randomness, no files or network, no \
imports beyond `jax` and `math`. PARAMS, N_LATENT and LATENT_NAMES must be plain literals.

# How a program is fitted and scored

You choose the structure and each parameter's bounds, never the values. Every mouse gets its own parameter \
values, constant over its sessions, fitted by gradient descent to the network's predictions on half of its \
sessions; so the program must be differentiable almost everywhere, and bounds should hold plausible values \
without being needlessly wide. The score comes from the mouse's other sessions. At every trial we compare the \
two systems' probabilities of left, right and ignore at three levels:

1. now, given the real history;
2. for the next trial, after each of the outcomes that did not happen on this trial (left or right, rewarded or \
not, or ignored);
3. two trials ahead, after each pair of outcomes that starts with one that did not happen.

On levels 2 and 3 your own `update` steps the program along the what-if outcomes, exactly as the network \
steps itself. So `update` must respond correctly to every outcome from every state, not only along the path the \
mouse took. The score is the share of the network's predictions explained: 100 x (1 - KL divergence from the \
network / KL divergence of a constant prediction), averaged over the three levels and pooled over the \
validation mice. 100 is a perfect copy; 0 is a constant. Differences below about {noise} may be noise.

# A good program

At most {p} parameters and {l} latent variables; larger programs are rejected before fitting. Give every \
parameter and latent variable a name and a role a neuroscientist would recognise: a learning rate, a choice \
trace, a belief about the current block, a level of engagement. Prefer one clear mechanism to several small \
corrections, and prefer changing how a latent variable is updated to adding another weighted trace. \
Parameters that always fit at a bound are flagged; remove them or fix their role.

# Feedback

For each program you see its score, the score by level, how each outcome moves the network's predictions and \
yours, the shape of those moves (how far an outcome moves the network from each starting point), what history predicts \
the part your update misses, how strongly a second lick's reward still acts after each kind of first lick, where in the session's recent history the two differ most, how much of the change from \
one session of a mouse to the next you follow, and the fitted parameters. \
These details come from a separate group of mice, the generation mice. Read them as evidence about the network's \
mechanism: a wrong average move means a wrong update size; a wrong shape means the update depends on the current \
latent variables in another way (for example, a surprising choice may overwrite a preference instead of adding to it); \
a low agreement (r), or a miss that history predicts, means the network's update depends on something yours ignores. \
Two updates that leave the same preference can still differ in what the next outcome does; the table of two licks in \
a row shows this. \
Parameters are fixed per mouse, but the network's activity adapts to each session as it goes on: it learns from the \
session's own trials how the mouse behaves today. A low share followed means your program has no latent variable that \
does this. The last table looks for what predicts your remaining errors. An error that is still correlated with itself \
after 100 trials needs a slow latent variable or a better use of one; errors that your own variables predict need \
another readout or another interaction between them, not another variable; a pair of quantities with a pattern in its \
table names the interaction.

# Your answer

In the DESCRIPTION, state first, in one or two sentences, the hypothesis about the network's computation behind \
your change, and which line of the feedback it addresses. Then give the new program in the format below.
"""

LIBRARY_HEADER = """
# Literature models, for reference

These are published models of mice and people in similar tasks. They were written for two choices, for \
sessions whose ignored trials were removed, with `init_latents(p, session)` and two logits. Borrow or combine their \
mechanisms, but write your program in the 3-response interface above.
"""


# The control search (the mice's own choices as the target): the same task, interface and program rules; only what
# is copied, how it is scored and what the feedback says differ.
CONTROL = (
    (TASK[:TASK.index("# The task and the network")], """\
You are improving a cognitive model of how mice behave in a dynamic foraging task. Each candidate is a short JAX \
program with a few named latent variables. We fit its parameters to each mouse and score how well it predicts what the \
mouse does next in sessions it was not fitted on. A large recurrent neural network predicts these mice better than \
every published cognitive model we have tested, so there is room to improve. Change the program's mechanism so that it \
predicts better, while it stays a model a neuroscientist can read and interpret.

"""),
    ("# The task and the network", "# The task"),
    (TASK[TASK.index("The network never sees"):TASK.index("About one trial in eleven")], """\
The program never sees any of that: it sees only the mouse's own sequence of left, right and ignored trials and their \
rewards. """),
    (TASK[TASK.index("fitted by gradient descent to the network's"):TASK.index("# A good program")], """\
fitted by gradient descent to the mouse's responses in half of its sessions; so the program must be differentiable \
almost everywhere, and bounds should hold plausible values without being needlessly wide. The score comes from the \
mouse's other sessions: the likelihood of what the mouse did on each trial (left, right or ignore), on a scale where 0 is \
a constant prediction and 100 is the neural network, pooled over the validation mice. Differences below about {noise} \
may be noise.

"""),
    (TASK[TASK.index("For each program you see its score, the score by level"):TASK.index("# Your answer")], """\
For each program you see its score, where in the session's recent history the mice and your program differ most, how \
much of the change from one session of a mouse to the next you follow, what predicts your remaining errors, and the fitted \
parameters. These details come from a separate group of mice, the generation mice. Read them as evidence about the \
mice's mechanism. An error that is still correlated with itself after 100 trials needs a slow latent variable or a better \
use of one; errors that your own variables predict need another readout or another interaction between them, not another \
variable; a pair of quantities with a pattern in its table names the interaction.

"""),
    ("the hypothesis about the network's computation behind", "the cognitive hypothesis behind"),
)


def control_task() -> str:
    text = TASK
    for old, new in CONTROL:
        assert text.count(old) == 1, old[:60]
        text = text.replace(old, new)
    return text


# The blind search: as the control, but no network is named, and nothing says what a comparison with one had shown.
BLIND = (
    (" A large recurrent neural network predicts these mice better than every published cognitive model we have tested, so "
     "there is room to improve.", ""),
    ("where 0 is a constant prediction and 100 is the neural network,", "where 0 is a constant prediction and 100 is every response "
     "foreseen, which no model can reach,"),
    ("differ most, how much of the change from one session of a mouse to the next you follow, what predicts your remaining "
     "errors, and the fitted parameters.", "differ most, and the fitted parameters."),
    (" An error that is still correlated with itself after 100 trials needs a slow latent variable or a better use of one; errors "
     "that your own variables predict need another readout or another interaction between them, not another variable; a pair of "
     "quantities with a pattern in its table names the interaction.", ""),
    (", and prefer changing how a latent variable is updated to adding another weighted trace", ""),
)


def blind_task() -> str:
    text = control_task()
    for old, new in BLIND:
        assert text.count(old) == 1, old[:60]
        text = text.replace(old, new)
    return text


# Sentences of the task that name a mechanism. Without them, a program that has the mechanism found it from the feedback.
HINTS = (" (for example, a surprising choice may overwrite a preference instead of adding to it)",
         TASK[TASK.index("Parameters are fixed per mouse, but"):TASK.index("The last table looks for")])


def task_message(with_library: bool, max_params: int, max_latent: int, noise: float, control: bool = False,
                 hints: bool = True, blind: bool = False) -> str:
    from mevolve.search.prompt import LIBRARY_HEADER as OLD, library

    text = blind_task() if blind else control_task() if control else TASK
    for hint in () if hints or control else HINTS:          # the control's text has neither sentence
        assert text.count(hint) == 1, hint[:60]
        text = text.replace(hint, "")
    text = text.format(p=max_params, l=max_latent, noise=f"{noise:g}")
    return text + (library().replace(OLD, LIBRARY_HEADER) if with_library else "")
