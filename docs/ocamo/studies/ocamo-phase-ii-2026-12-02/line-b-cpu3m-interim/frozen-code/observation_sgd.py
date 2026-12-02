"""Wall-time SGDSchaul adapter with a separate physical observation clock."""
from copy import deepcopy
import numpy as np
from phase_ii.line_b.search import LIMIT, paper_tracker

class ObservationSchaul:
    def __init__(self):
        self.tracker=paper_tracker(np.zeros(3))
        self.last_observation=0
        self.intra_observation_iterations=0

    def step(self, observation, objective, publish):
        """Commit only a complete, legal, on-time stencil and its proposal."""
        if observation < self.last_observation or observation < 1:
            raise ValueError("SGDSchaul received an invalid observation order")
        repeat=observation==self.last_observation
        if repeat and self.tracker.accepted<=10:
            raise ValueError("SGDSchaul burn-in can only consume distinct observations")
        trial=deepcopy(self.tracker)
        if np.any(np.abs(trial.theta)+.001>LIMIT):
            return None
        count=trial.accepted
        result=trial.update(objective)
        if repeat:
            trial.accepted=count
        if np.any(np.abs(trial.theta)>LIMIT) or not publish(trial.theta):
            return None
        self.tracker=trial
        self.last_observation=observation
        if repeat:
            self.intra_observation_iterations+=1
        return result
