"""RAD on the Rainbow backbone using the Atari DrQ augmentations."""

from __future__ import annotations

from sslrl.agents.rainbow_agent import Agent as RainbowAgent
from sslrl.utils.drq_augmentations import random_intensity, random_shift


class Agent(RainbowAgent):
    """Rainbow with random-shift and intensity augmentation of RL inputs."""

    def __init__(self, args, env):
        super().__init__(args, env)
        augmentation = tuple(getattr(args, "augmentation", ("shift", "intensity")))
        # ("shift", "intensity") is the published RAD-Rainbow setting and the default. ("shift",)
        # is the augmentation-matched control for the reviewer: CURL's views get a replication-pad-4
        # random shift and nothing else, so this arm applies the same operation to the RL inputs.
        if augmentation not in {("shift", "intensity"), ("shift",)}:
            raise ValueError(
                "RAD-Rainbow supports the Atari DrQ augmentations in order "
                "['shift', 'intensity'] or shift alone ['shift']; got "
                f"{list(augmentation)}"
            )
        self.use_intensity = augmentation == ("shift", "intensity")
        self.intensity_scale = float(getattr(args, "intensity_scale", 0.1))

    def _augment(self, observations):
        shifted = random_shift(observations)
        if not self.use_intensity:
            return shifted
        return random_intensity(shifted, scale=self.intensity_scale)

    def _augment_replay_states(self, states, next_states):
        return self._augment(states), self._augment(next_states)
