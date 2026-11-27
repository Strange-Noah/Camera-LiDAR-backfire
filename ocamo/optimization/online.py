"""Optimizer boundary. Callbacks receive the observed prefix, never GT."""
from dataclasses import dataclass
from time import perf_counter, process_time
from typing import Protocol

import numpy as np

from ocamo.full_method.core import PaperTracker
from .objective import PrefixObjective, rotation_key


class Optimizer(Protocol):
    @property
    def theta(self): ...

    @property
    def minimum_calls(self) -> int: ...

    def update(self, objective: "BudgetedObjective") -> dict: ...


class SGDSchaul:
    minimum_calls = 7

    def __init__(self, initial=(0., 0., 0.)):
        self.tracker = PaperTracker()
        self.tracker.theta = np.asarray(rotation_key(initial))

    @property
    def theta(self):
        return self.tracker.theta

    def update(self, objective):
        return self.tracker.update(objective.current)


@dataclass(frozen=True)
class Evaluation:
    theta: tuple
    loss: float
    prefix: int
    scope: str
    numerical_calls: int
    logical_frames: int
    physical_frames: int


class BudgetedObjective:
    def __init__(self, prefix, max_calls):
        if not isinstance(max_calls, int) or max_calls < 0:
            raise ValueError("Expected a nonnegative numerical-call budget")
        self._prefix = prefix
        self._max_calls = max_calls
        self._rows = []

    @property
    def rows(self):
        return tuple(self._rows)

    @property
    def remaining(self):
        return self._max_calls - len(self._rows)

    def current(self, theta):
        return self._evaluate(theta, "current")

    def cumulative(self, theta):
        return self._evaluate(theta, "cumulative")

    def _evaluate(self, theta, scope):
        if self.remaining < 1:
            raise RuntimeError("Numerical evaluation budget exhausted")
        key = rotation_key(theta)
        p = self._prefix
        value = p.current(key) if scope == "current" else p.evaluate(key)
        self._rows.append(Evaluation(key, value, p.size, scope, len(self._rows) + 1,
                                     p.logical_frames, p.physical_frames))
        return value

    def best(self, scope):
        """Best at the current scope and prefix; losses across prefixes are incomparable."""
        return min((row for row in self._rows if row.scope == scope),
                   default=None, key=lambda row: row.loss)


class OnlineRun:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.prefix = PrefixObjective()
        self.history = []

    def observe(self, frame, max_calls):
        objective = BudgetedObjective(self.prefix, max_calls)
        if objective.remaining < self.optimizer.minimum_calls:
            raise ValueError("Budget cannot cover an optimizer update")
        self.prefix.append(frame)
        start_wall, start_cpu = perf_counter(), process_time()
        status = self.optimizer.update(objective)
        record = {
            "token": frame.token, "prefix": self.prefix.size, "status": status,
            "theta": rotation_key(self.optimizer.theta), "evaluations": objective.rows,
            "best_current": objective.best("current"),
            "best_cumulative": objective.best("cumulative"),
            "wall_seconds": perf_counter() - start_wall,
            "cpu_seconds": process_time() - start_cpu,
        }
        self.history.append(record)
        return record
