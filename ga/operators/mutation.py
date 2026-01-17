"""
File: ga/operators/mutation.py
Purpose:
    Define gaussian mutation function for genetic algorithm.

The function applies a noise value to each gene of a solution with a probability,
allowing for random variations in the offspring.

M33174 Artificial Intelligence — Part 1 (Genetic Algorithm)
"""


import numpy as np

def gaussian_mutation(x, sigma, p, rng):

    """Define gaussian mutation function for genetic algorithm.
    
    Args:
        x: representing the solution's genes
        sigma: standard deviation of the gaussian noise
        p: probability of mutation per gene
        rng: np.random.Generator instance for reproducibility

    Returns:
        Mutated offsrping solution

    """

    y = x.copy()
    mask = rng.random(y.shape) < p
    y[mask] += rng.normal(0.0, sigma, size=mask.sum()) 
    return y
