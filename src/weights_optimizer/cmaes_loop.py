"""Derivative-free CMA-ES evolutionary optimizer decoupled from PyTorch."""

from typing import Any, Callable, List, Optional

import cma
import numpy as np


class CMAESOptimizer:
    """Pure NumPy CMA-ES evolutionary loop for continuous weight vectors.

    Parameters
    ----------
    x0 : np.ndarray, optional
        Initial 1D parameter vector. Preferred decoupled entry point.
    sigma0 : float, default 0.1
        Initial standard deviation for mutations.
    popsize : int, default 16
        Population size per generation.
    penalty_score : float, default 100.0
        Fitness assigned when evaluation returns ``None``, ``NaN``, or ``Inf``.
    seed : int, default 42
        Random seed for CMA-ES reproducibility.
    predictor_model : Any, optional
        Optional legacy fallback used only to extract ``x0`` via
        ``predictor_model.get_weights_vector()`` when ``x0`` is omitted.
        ``CMAESOptimizer`` never mutates or checkpoints the model directly.
    """

    def __init__(
        self,
        x0: Optional[np.ndarray] = None,
        sigma0: float = 0.1,
        popsize: int = 16,
        penalty_score: float = 100.0,
        seed: int = 42,
        predictor_model: Optional[Any] = None,
    ):
        if x0 is None:
            if predictor_model is None:
                raise ValueError(
                    "CMAESOptimizer requires either x0 (1D numpy array) "
                    "or predictor_model to extract initial weights."
                )
            x0 = predictor_model.get_weights_vector()

        self.x0 = np.asarray(x0, dtype=np.float64).ravel()
        self.sigma0 = float(sigma0)
        self.popsize = int(popsize)
        self.penalty_score = float(penalty_score)
        self.seed = int(seed)

        print(
            f"[INFO] Initializing CMA-ES with Search Space Dimension (N): "
            f"{len(self.x0)}"
        )

        self.es = cma.CMAEvolutionStrategy(
            self.x0,
            self.sigma0,
            inopts={"popsize": self.popsize, "seed": self.seed},
        )

    def optimize(
        self,
        evaluate_population_fn: Callable[[List[np.ndarray]], List[float]],
        max_generations: int = 100,
        generation_callback: Optional[Callable[[int, np.ndarray], None]] = None,
    ) -> np.ndarray:
        """Execute the Ask-Evaluate-Tell evolutionary optimization loop.

        Weight persistence and checkpointing are owned by the caller via
        ``generation_callback(generation, best_weights)``.
        """
        generation = 0

        while not self.es.stop() and generation < max_generations:
            print(f"\n{'=' * 40}")
            print(f"--- Generation {generation + 1}/{max_generations} ---")
            print(f"{'=' * 40}")

            solutions = self.es.ask()
            raw_fitness_scores = evaluate_population_fn(solutions)

            fitness_scores: List[float] = []
            for idx, score in enumerate(raw_fitness_scores):
                if score is None or np.isnan(score) or np.isinf(score):
                    fitness_scores.append(self.penalty_score)
                    print(
                        f"[WARNING] CFD Failure detected for Candidate {idx}. "
                        f"Applying penalty: {self.penalty_score}"
                    )
                else:
                    fitness_scores.append(float(score))

            self.es.tell(solutions, fitness_scores)
            best_weights = self.es.result.xbest

            print(f"[INFO] Best Cd this generation: {self.es.result.fbest:.4f}")

            if generation_callback is not None:
                generation_callback(generation + 1, best_weights)

            generation += 1

        print("\n[SUCCESS] Optimization complete or convergence criteria met.")
        return self.es.result.xbest
