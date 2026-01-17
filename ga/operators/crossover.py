"""
File: ga/operators/crossover.py
Purpose:
    Define BLX-alpha crossover function for genetic algorithm.

This function generates a child solution by combining two parent solutions, by choosing genes
from a range that extends beyond the parents' gene values, controlled by the alpha parameter.

M33174 Artificial Intelligence — Part 1 (Genetic Algorithm)

"""



import numpy as np

def blx_alpha(p1, p2, alpha, rng):

    """Define BLX-alpha crossover function for genetic algorithm.
    
    Args:
        p1: representing parent 1's genes
        p2: representing parent 2's genes
        alpha: float controlling the range beyond parents' gene values
        rng: np.random.Generator instance for reproducibility

    Returns:
        Offspring solution with combined genes

    """

    cmin = np.minimum(p1, p2)
    cmax = np.maximum(p1, p2)
    diff = cmax - cmin
    return rng.uniform(cmin - alpha * diff, cmax + alpha * diff)