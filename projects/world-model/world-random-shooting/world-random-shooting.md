## Planning inside a model

Model-free methods learn which actions are good by trying them in the real environment many times. Model-based methods learn how the environment works and then search for good actions in imagination. Sutton's Dyna architecture (1991) first combined the two; PETS (Chua et al. 2018) and PlaNet (Hafner et al. 2019) plan with learned models directly.

## Why only the first action

The model is imperfect and errors grow with every imagined step, so the plan's later actions are the least reliable. Taking only the first action, observing the real result, and planning again from there is called model predictive control.