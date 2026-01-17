"""
File: ga/operators/selection.py
Purpose:
    Define elite selection function for genetic algorithm.

Preserves the top-performing individuals from the population based on their fitness scores.

M33174 Artificial Intelligence — Part 1 (Genetic Algorithm)
"""

import numpy as np 

def select_elite_individuals(population, fitness, elite_k):
    
    """Define elite selection function for genetic algorithm.
    
    Args:
        population: List of solutions in the current generation
        fitness: Fitness scores corresponding to population
        elite_k: Number of top individuals to select

    Returns:
        List of elite individuals

    """

    elite_idx = np.argsort(fitness)[:elite_k]
    elites = [population[i].copy() for i in elite_idx]
    return elites