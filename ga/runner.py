"""
File: ga/runner.py
Purpose:
    run a genetic algorithm to optimise spider poses.

M33174 Artificial Intelligence — Part 1 (Genetic Algorithm)

"""



import os 
import sys
import numpy as np
import matplotlib.pyplot as plt
from ga.encoding import random_pose, clamp_pose
from ga.operators.crossover import blx_alpha
from ga.operators.mutation import gaussian_mutation
from ga.operators.selection import select_elite_individuals


class ConsoleGAReporter:
    """Pretty-print GA progress inline (uses carriage return when possible)."""

    def __init__(self, label: str, report_every: int = 10):
        self.label = label
        self.report_every = max(1, int(report_every))
        self._isatty = sys.stdout.isatty()

    def __call__(self, current_gen: int, total_gen: int, best: float, mean: float):
        if (current_gen % self.report_every) and current_gen != total_gen:
            return
        text = (f"[{self.label}] gen {current_gen:03d}/{total_gen:03d}  "
                f"best={best:.4f}  mean={mean:.4f}")
        end = "\r" if self._isatty and current_gen < total_gen else "\n"
        print(text, end=end, flush=True)



def run_genetic_algorithm(fitness_fn, pop=150, gens=200, elite_k=15,
                alpha=0.25, pmut=0.1, sigma_deg=12, seed=0,
                progress=None, report_every=20, plot_loss=False):
    

    """Run a genetic algorithm to optimise spider poses.

    Conventions:
        - fitness_fn returns a penalty; lower is better.
        - Selection uses elitism (top-k by lowest penalty).
        - Reproduction uses BLX-a crossover and Gaussian mutation.

    Args:
        fitness_fn: Function to evaluate fitness of a pose
        pop: Population size
        gens: Number of generations
        elite_k: Number of elite individuals to carry over each generation
        alpha: BLX-alpha crossover parameter
        pmut: Probability of mutation per gene
        sigma_deg: Standard deviation for Gaussian mutation (in degrees)
        seed: Random seed for reproducibility
        progress: Optional callback for progress reporting
        report_every: Interval for console reporting if no progress callback
        plot_loss: Whether to plot fitness over generations

    Returns:
        best: Best pose found (1x24 vector),
        best_hist: Array of best fitness scores per generation,
        mean_hist: Array of mean fitness scores per generation
    
    """

    rng = np.random.default_rng(seed)
    sigma = np.deg2rad(sigma_deg)

    # Initial population + evaluation
    population = [random_pose(rng) for _ in range(pop)]
    fitness = np.array([fitness_fn(ind) for ind in population])

    # Track statistics 
    initial_best = float(fitness.min())
    initial_mean = float(fitness.mean())
    best_hist, mean_hist = [initial_best], [initial_mean]

    if progress is not None:
        progress(0, gens, initial_best, initial_mean)

    # Main GA loop
    for g in range(gens):

        elites = select_elite_individuals(population, fitness, elite_k)
        new_pop = elites.copy()

        # reproduction and mutation
        while len(new_pop) < pop:
            i1, i2 = rng.integers(0, len(population), size=2)
            child = blx_alpha(population[i1], population[i2], alpha, rng)
            child = gaussian_mutation(child, sigma, pmut, rng)
            child = clamp_pose(child)
            new_pop.append(child)

        # Next generation
        population = new_pop[:pop]
        fitness = np.array([fitness_fn(ind) for ind in population])

        # Record stats for current generation
        current_best = float(fitness.min())
        current_mean = float(fitness.mean())
        best_hist.append(current_best)
        mean_hist.append(current_mean)

        if progress is not None:
            progress(g + 1, gens, current_best, current_mean)
        elif report_every and ((g + 1) % report_every == 0 or (g + 1) == gens):
            print(f"[GA] gen {g+1}/{gens}  best={current_best:.4f}  mean={current_mean:.4f}")

    # Return best individual found
    best = population[int(np.argmin(fitness))]

    # Plot loss if requested
    if plot_loss:
        os.makedirs("outputs", exist_ok=True)  
        plt.figure(figsize=(10, 5))
        plt.plot(best_hist, label="Best fitness", color="blue", marker='o', markevery=[0])
        plt.plot(mean_hist, label="Mean fitness", color="orange", linestyle="--")
        plt.scatter(0, best_hist[0], color='red', zorder=5, label='First generation best')
        plt.title("Fitness over Generations")
        plt.xlabel("Generation")
        plt.ylabel("Fitness")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("outputs/loss_plot.png")
        plt.close()
        print("Saved loss plot to output/loss_plot.png")


    return best, np.array(best_hist), np.array(mean_hist)
