"""GRU distillation (studies repo, study 42): programs scored by how well they copy a frozen GRU.

The teacher is a trained 3-way GRU. For every trial it says how likely left, right and ignore are now
(factual), after each possible outcome of this trial (one-step) and after each pair of outcomes
(two-step). A program is fitted per mouse to those predictions, stepping every branch with its own
update rule, and scored on sessions neither the program nor the teacher's embedding was fitted on.
"""
