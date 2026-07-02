import numpy as np
import torch
import cma
from typing import Callable, List

class CMAESOptimizer:
    """
    Master evolutionary loop bridging the PyTorch neural network with the 
    derivative-free CMA-ES algorithm for Zero-Shot Inverse Aerodynamic Design.
    """
    def __init__(
        self,
        predictor_model: torch.nn.Module,
        sigma0: float = 0.1,
        popsize: int = 16,
        penalty_score: float = 100.0,
        seed: int = 42
    ):
        """
        Initializes the CMA-ES optimizer with the GNN's initial weights.
        
        Args:
            predictor_model: The ControlParametersPredictor instance (must be in 'learning' mode).
            sigma0: Initial standard deviation for weight mutations.
            popsize: Number of mutated networks evaluated per generation (should match MPI cores).
            penalty_score: Default fitness score assigned if the CFD solver crashes.
            seed: Random seed for CMA-ES reproducibility.
        """
        self.model = predictor_model
        self.sigma0 = sigma0
        self.popsize = popsize
        self.penalty_score = penalty_score
        self.seed = seed

        # Extract initial random weights flattened into a 1D NumPy array (x0)
        self.x0 = self.model.get_weights_vector()
        
        print(f"[INFO] Initializing CMA-ES with Search Space Dimension (N): {len(self.x0)}")

        # Initialize the official CMAEvolutionStrategy
        self.es = cma.CMAEvolutionStrategy(
            self.x0,
            self.sigma0,
            inopts={'popsize': self.popsize, 'seed': self.seed}
        )

    @torch.no_grad()
    def optimize(
        self,
        evaluate_population_fn: Callable[[List[np.ndarray]], List[float]],
        max_generations: int = 100,
        generation_callback: Callable[[int, np.ndarray], None] = None
    ) -> np.ndarray:
        """
        Executes the Ask-Evaluate-Tell optimization loop.
        
        Args:
            evaluate_population_fn: A decoupled callback function provided by the Orchestrator.
                                    It takes a list of weight vectors, runs the batch CFD 
                                    evaluations, and returns a list of Cd fitness scores.
            max_generations: Maximum number of epochs to run.
            generation_callback: Optional callback invoked at the end of each generation.
            
        Returns:
            The optimized 1D weight vector (theta_opt).
        """
        generation = 0

        while not self.es.stop() and generation < max_generations:
            print(f"\n{'='*40}")
            print(f"--- Generation {generation + 1}/{max_generations} ---")
            print(f"{'='*40}")

            # 1. Ask: Generate a population (lambda) of mutated weight vectors
            solutions = self.es.ask()

            # 2. Evaluate: Pass the population to the decoupled CFD orchestrator
            raw_fitness_scores = evaluate_population_fn(solutions)

            # 3. Failsafe (Validation & Error Handling): 
            # Catch NaN/Inf crashes and apply the penalty score to guide the optimizer away.
            fitness_scores = []
            for idx, score in enumerate(raw_fitness_scores):
                if score is None or np.isnan(score) or np.isinf(score):
                    fitness_scores.append(self.penalty_score)
                    print(f"[WARNING] CFD Failure detected for Candidate {idx}. Applying penalty: {self.penalty_score}")
                else:
                    fitness_scores.append(score)

            # 4. Tell: Update the internal covariance matrix and mean
            self.es.tell(solutions, fitness_scores)

            # 5. Checkpoint: Persist the best weights to disk
            best_weights = self.es.result.xbest
            self.model.set_weights_vector(best_weights)
            self.model.save_weights()
            
            print(f"[INFO] Best Cd this generation: {self.es.result.fbest:.4f}")
            print(f"[INFO] Model weights successfully checkpointed to disk.")

            if generation_callback is not None:
                generation_callback(generation + 1, best_weights)

            generation += 1

        print("\n[SUCCESS] Optimization complete or convergence criteria met.")
        return self.es.result.xbest