import numpy as np

# Adjust this import based on your exact module structure
from src.aerodynamic_optimizer.weights_optimizer.cmaes_loop import CMAESOptimizer
""" 
Run:    
    python -m pytest tests/weights_optimizer/test_weights_optimizer.py
"""

# ==========================================
# 1. Mocks & Stubs
# ==========================================

class MockPredictor:
    """
    A dummy version of ControlParametersPredictor. 
    It just holds a numpy array of weights and tracks if it was saved.
    """
    def __init__(self, num_params: int = 20):
        # Initialize weights far away from zero (e.g., all 5.0)
        self.weights = np.ones(num_params) * 5.0
        self.save_called = False

    def get_weights_vector(self) -> np.ndarray:
        return self.weights

    def set_weights_vector(self, weights: np.ndarray) -> None:
        self.weights = weights

    def save_weights(self) -> None:
        self.save_called = True


def mock_orchestrator_evaluation(population: list[np.ndarray]) -> list[float]:
    """
    A dummy Orchestrator evaluation loop.
    Instead of calculating CFD drag, it calculates a simple "Sphere function"
    (the sum of squared weights), where the optimal answer is exactly 0.0.
    """
    scores = []
    for idx, weights in enumerate(population):
        # Let's deliberately simulate a CFD crash for the first candidate in every batch
        # to test the optimizer's NaN failsafe mechanism.
        if idx == 0:
            scores.append(np.nan)
        else:
            # The fitness is the sum of squares. Closer to 0 is better.
            fitness = float(np.sum(weights ** 2))
            scores.append(fitness)
            
    return scores


# ==========================================
# 2. Test Execution
# ==========================================

def test_cmaes_convergence():
    """
    Tests if the CMAESOptimizer successfully minimizes the objective function,
    handles NaN crashes, and updates the mocked model.
    """
    print("\n--- Starting CMA-ES Optimizer Test ---")
    
    # 1. Setup the dummy model
    num_params = 20
    mock_model = MockPredictor(num_params=num_params)
    
    # Check initial fitness (Sum of squares of twenty 5.0s = 500.0)
    initial_fitness = np.sum(mock_model.get_weights_vector() ** 2)
    print(f"Initial Fitness (Lower is better): {initial_fitness}")
    
    # 2. Instantiate the Optimizer
    penalty_value = 1000.0
    optimizer = CMAESOptimizer(
        predictor_model=mock_model,
        sigma0=0.5,
        popsize=8,
        penalty_score=penalty_value,
        seed=2026
    )
    
    # 3. Run the optimization loop (max 100 generations)
    best_weights = optimizer.optimize(
        evaluate_population_fn=mock_orchestrator_evaluation,
        max_generations=100
    )
    
    # 4. Assertions to prove the engine works
    final_fitness = np.sum(best_weights ** 2)
    
    print(f"\nFinal Fitness after optimization: {final_fitness:.6f}")
    
    # The optimizer should have dramatically reduced the fitness score toward 0.0
    assert final_fitness < initial_fitness, "Optimizer failed to minimize the function!"
    assert final_fitness < 1.5, "Optimizer did not converge sufficiently close to 0.0."
    
    # Ensure the optimizer correctly saved the weights to our model
    assert mock_model.save_called, "Optimizer did not call save_weights() on the model!"
    
    # Verify the model's internal state matches the best found weights
    np.testing.assert_array_equal(
        mock_model.get_weights_vector(), 
        best_weights, 
        err_msg="The best weights were not injected back into the model!"
    )
    
    print("--- Test Passed: CMA-ES successfully optimized the mocked weights! ---")

if __name__ == "__main__":
    test_cmaes_convergence()