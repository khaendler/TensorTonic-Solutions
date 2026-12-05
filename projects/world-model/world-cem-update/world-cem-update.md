## The cross-entropy method

CEM treats planning as optimization and searches for the action sequence with the highest predicted return. Each round it samples from a Gaussian, keeps the top few samples and moves the Gaussian onto them, so the samples concentrate around good plans. PlaNet (Hafner et al. 2019) plans with 10 rounds of 1000 candidates, refitting to the best 100, over a horizon of 12 steps.

## Why clip before refitting

The environment only accepts actions inside its limits. If you refit to unclipped samples, the mean can drift outside the limits, where every sample is clipped to the same edge value and the search stops making progress.