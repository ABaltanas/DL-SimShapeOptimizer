"""Unit tests for the decoupled pure-NumPy CMAESOptimizer."""

import numpy as np

from aerodynamic_optimizer.weights_optimizer.cmaes_loop import CMAESOptimizer


def mock_orchestrator_evaluation(population: list[np.ndarray]) -> list[float]:
    """Sphere-function fitness with deliberate NaN crash on candidate 0."""
    scores = []
    for idx, weights in enumerate(population):
        if idx == 0:
            scores.append(np.nan)
        else:
            scores.append(float(np.sum(weights**2)))
    return scores


def test_cmaes_convergence():
    """Verify CMAESOptimizer minimizes the objective, traps NaN, and fires callback."""
    num_params = 20
    x0 = np.ones(num_params) * 5.0
    initial_fitness = float(np.sum(x0**2))

    optimizer = CMAESOptimizer(
        x0=x0,
        sigma0=0.5,
        popsize=8,
        penalty_score=1000.0,
        seed=2026,
    )

    checkpoints = []

    def on_generation(gen_idx: int, best_vec: np.ndarray) -> None:
        checkpoints.append((gen_idx, best_vec.copy()))

    best_weights = optimizer.optimize(
        evaluate_population_fn=mock_orchestrator_evaluation,
        max_generations=100,
        generation_callback=on_generation,
    )

    final_fitness = float(np.sum(best_weights**2))
    assert final_fitness < initial_fitness, "Optimizer failed to minimize the function!"
    assert final_fitness < 1.5, "Optimizer did not converge sufficiently close to 0.0."
    assert len(checkpoints) > 0, "Optimizer did not invoke generation_callback!"
    assert checkpoints[-1][1].shape == (num_params,)
