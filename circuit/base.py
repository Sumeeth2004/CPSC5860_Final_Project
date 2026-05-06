"""
circuit/base.py
---------------
Abstract base class for circuit models (both synthetic and SPICE-based).
All circuit models expose the same interface so the FTBO optimizer is
simulator-agnostic.
"""

from abc import ABC, abstractmethod
import numpy as np


class CircuitBase(ABC):
    """
    Interface contract for any circuit model.

    Subclasses must implement:
        evaluate(x, s)   -> dict of performance metric values
        passes(x, s)     -> bool  (all specs met)

    Attributes (set by subclass or constructor)
    -------------------------------------------
    n_design   : int   – number of design variables
    n_process  : int   – number of process variation variables
    design_bounds : (n_design, 2) ndarray  – [lower, upper] for each variable
    specs      : dict  – {'metric_name': ('>=', threshold) | ('<=', threshold)}
    """

    @property
    @abstractmethod
    def n_design(self) -> int: ...

    @property
    @abstractmethod
    def n_process(self) -> int: ...

    @property
    @abstractmethod
    def design_bounds(self) -> np.ndarray: ...

    @property
    @abstractmethod
    def specs(self) -> dict: ...

    @abstractmethod
    def evaluate(self, x: np.ndarray, s: np.ndarray) -> dict:
        """
        Compute circuit performance metrics.

        Parameters
        ----------
        x : (n_design,) array  – design variables
        s : (n_process,) array – process variation sample

        Returns
        -------
        metrics : dict[str, float]
        """

    def passes(self, x: np.ndarray, s: np.ndarray) -> bool:
        """
        Return True if all specs are satisfied at (x, s).
        Uses the specs dict defined by the subclass.
        """
        metrics = self.evaluate(x, s)
        for name, (direction, threshold) in self.specs.items():
            val = metrics[name]
            if direction == ">=" and val < threshold:
                return False
            if direction == "<=" and val > threshold:
                return False
        return True

    def nominal_performance(self, x: np.ndarray) -> dict:
        """Performance at TT corner (s = 0)."""
        return self.evaluate(x, np.zeros(self.n_process))

    def sample_random_design(self, rng=None) -> np.ndarray:
        """Uniform random design within bounds."""
        if rng is None:
            rng = np.random.default_rng()
        bounds = self.design_bounds
        return rng.uniform(bounds[:, 0], bounds[:, 1])

    def passes_batch(self, x: np.ndarray, s_batch: np.ndarray,
                     n_workers: int = 1) -> list[bool]:
        """
        Evaluate passes() for a batch of process samples.
        Default: sequential. Override in subclasses for parallel evaluation.
        """
        return [self.passes(x, s) for s in s_batch]
