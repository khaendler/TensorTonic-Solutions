## Why planners exploit models

A planner is an optimizer, and an optimizer pointed at an imperfect model finds the model's mistakes. Any region where the model predicts too much reward is exactly where the search goes. Ha and Schmidhuber (2018) saw an agent learn to cheat inside its learned dream, and Janner et al. (2019) describe the same exploitation of model errors in long rollouts.

## Disagreement as a warning

PETS (Chua et al. 2018) trains an ensemble of models and plans through all of them, scoring each plan by its average predicted return over the members. That average alone can still be too optimistic where the data was thin. Subtracting the spread of the members' predictions, as here, is a simple extra step (PETS itself does not do it) that prefers plans staying where the members agree, which is where the data was. How large caution should be depends on the task and has to be tuned. With too little, the planner still chases model errors, and with too much, it refuses to go anywhere new.