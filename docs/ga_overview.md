Genetic Algorithm Overview (Part 1 Coursework)
-------------------------------------------
! - The discussed files below can be found within 'ga/'

Chromosome Encoding (encoding.py)
------------------
- Representation 24 real-valued joint angles 
- Initially randomly generated with the clamped (min/max) limit 
- Consistent ordering of joints
- Compatible with real-value mutation and crossover techniques 

Fitness Function (fitness_function.py)
------------------
- The goal of the fitness function is to measure how good an individual is. Taking into account stability, symmetry and realism of joint angles.
- Components 
    - Joint centering: punish angles too far from the mid-range for smoothness
    - Ground safety: Punish feet being too high or below ground
    - Radial Spread: Encourages feet to be at a preffered distance from the body
    - Coxa yaw moderation: Discourages extreme rotation in the first joint (coxa)
    - Symmetry: Punish large differece between left and right legs 
- Weighted sum: Each of the components are scaled depending on their importance. The lower the sum, the better the pose.
- GA compatibility: The functions returns one fitness value per pose, allowing for simple comparison during selection.

Genetic Operators (operators/*)
------------------

- Mutation: Guassian Mutation - Adds a possibility that small real-value noise gets added to genes.  
- Crossover: BLX-Alpha - Generates offspring by choosing value around the two parent genes for each gene. 
- Selection: Elitism selection - Selects the top k individuals from the current population and copies them to the next generation unchanged.

- All operaters have tunable paramters, allowing for tuning. These operators were selected as they are compatible with a real-value chromosone encoding, produce incremental changes to poses and keeping poses plausible while maintaining diversity. 

Algorithm Design (runner.py)
------------------

- Initialisation 
    - A popultation of specified size is randomly generated. Individuals are generated using the 'random_pose' function.
    - The fitness is the evaluated using the fitness function and stored in an array.
- Selection 
    - The best 'k' individuals are preserved using 'select_elite_individuals'.
- Reproduction
    - The remaining popultation is filled by randomly selecting parents and applying BLX-Alpha crossover to produce an offspring. Random selection allows for genetic diversity, allowing even week solutions a chance to contribute.
    - Each child also has 'guassian_mutation' applied, allowing for more diversity in solutions
- Evaluation 
    - Each new generation is evaluated by the fitness function - keeping track of the best and mean fitness values for analysis.
- Termination
    - The algorithm terminates after a specified number of generations.
    
- Tunable parameters include: 
    - pop - number of individuals in each generation
    - gens - number of generations to run
    - elite_k - number of top individuals preserved each generation
    - alpha - crossover factor for BLX-α; larger values allow children to explore beyond the parents’ traits
    - pmut - probability of mutating each gene
    - sigma_deg - standard deviation of Gaussian mutation, controlling mutation magnitude
    - seed - sets the random state for reproducibility

    - Optimsied paramaters after testing: pop=50, gens=150, elite_k=15, alpha=0.25, pmut=0.1, sigma_deg=12

