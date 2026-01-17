"""
File: ga/fitness_function.py
Purpose:
    Compute the fitness score for a given staric spider pose (1x24 vector of joint angles)

This function evaluates how "good" a spider pose is based on multiple criteria, 
guiding the GA toward more stable, symettrical, and physicall plausible configurations.

The lower the penalty score, the higher the fitness of the pose.

M33174 Artificial Intelligence — Part 1 (Genetic Algorithm)

"""

import numpy as np
from core.spider_model import SpiderModel, LIM_COXA, LIM_FEMUR, LIM_TIBIA


def pose_fitness(model: SpiderModel, pose24: np.ndarray) -> float:
    """Evaluate the fitness of a single 24-joint spider pose.
    
    Args:
        model: SpiderModel instance with kinematics parameters
        pose24: np.ndarray of shape (24,) representing joint angles 

    Returns:
        float fitness score (lower is better)

    The evaluation combines criteria:
    1. Joint centering - penalise angles far from mid-range
    2. Ground safety - ensure that feet are to close to, but not below, ground level
    3. Radial spread - feet roughly evenly spread around body at a preferred distance
    4. Modest coxa yaw - penalise extreme coxa angles, ie. legs pointing too far foward/back
    5. Symmetry - encourage left/right leg mirroring
    """
    # Unpack angles
    x = pose24

    # Forward kinematics 
    # Get joint positions for all legs
    # Each leg returns four 3D point: base, coxa, femur, foot
    legs_points = []
    for li in range(8):
        a, b, c = x[3 * li:3 * li + 3]
        foot, joints = model.fk_leg(li, a, b, c)
        legs_points.append(joints)
    legs_points = np.stack(legs_points, axis=0)

    # 1) Joint centering penalty
    # Encourages all joints to be near the centre of their allowed range
    # Prevents extreme poses near the limits of joints
    jpen = 0.0
    for i, ang in enumerate(x):
        lo, hi = [LIM_COXA, LIM_FEMUR, LIM_TIBIA][i % 3]
        mid = 0.5 * (lo + hi)
        span = (hi - lo) / 2
        jpen += ((ang - mid) / span) ** 2
    jpen *= 0.02

    # 2) Ground safety penalty
    # Penalise feet being below ground (negative z)
    # or too high above ground
    z = legs_points[:, -1, 2]
    target_z = model.ground_z
    dz = z - target_z

    below_pen = np.clip(-dz, 0, None) # feet under ground   
    above_pen = np.clip(dz, 0, None) # feet above ground
    ground_pen = (
        60.0 * below_pen.mean()  # strong penalty for feet below ground
        + 15.0 * above_pen.mean() # softer penalty for feet hovering
        + 10.0 * (dz**2).mean() # smoothness penalty
    )

    # 3) Radial spread penalty
    # Make sure feet are roughly evenly spread around the body
    # not tucked in too close or too extended 
    xy_feet = legs_points[:, -1, :2]
    r = np.linalg.norm(xy_feet, axis=1)
    target_r = model.preferred_foot_radius()
    radial_pen = ((r - target_r) ** 2).mean()

    # 4) Modest coxa yaw penalty 
    # Prevent the coxa joints from extreme angles
    # which would cause unreleastic poses, such as leg crossing 
    theta1s = x[0::3]  # every third angle = all coxa angles
    max_dev = 0.45      # allowable deviation 
    deviation = np.abs(theta1s)

    coxa_pen = np.sum(np.where(deviation > max_dev, (deviation - max_dev)**2, 0.0))
    coxa_pen *= 100.0  # weighted strongly to discourage large yaw angles

    # 5) Symmetry penalty
    # Encourage left/right let symmetry
    # Pairs are arranged symmetrically around the spider's body
    # Original left/right symmetry pairs
    # Left/right symmetry pairs (strong symmetry)
    lr_pairs = [(0, 7), (1, 6), (2, 5), (3, 4)]

    # Front/back adverse symmetry pairs (if one moves left, other moves right)
    fb_pairs = [(0, 3), (1, 2), (4, 7), (5, 6)]

    symmetry_pen = 0.0

    # Left/right symmetry
    for li, ri in lr_pairs:
        left = x[3*li : 3*li+3]
        right = x[3*ri : 3*ri+3]
        mirror = np.array([-1, 1, 1])  # invert coxa angle for mirroring
        diff = left - right * mirror
        symmetry_pen += np.sum(diff**2)
    symmetry_pen *= 5.0  # weight for left/right symmetry

    # Front/back adverse symmetry
    for fi, bi in fb_pairs:
        front = x[3*fi : 3*fi+3]
        back  = x[3*bi : 3*bi+3]
        mirror = np.array([-1, 1, 1])  # invert coxa for adverse symmetry
        diff = front - back * mirror
        symmetry_pen += np.sum(diff**2)
    symmetry_pen *= 2.0  # smaller weight for adverse symmetry



    # Combine all penalties into total fitness
    # weighted sum - lower total means more stable, plausible pose
    fitness = (
        jpen +
        symmetry_pen +
        coxa_pen +
        radial_pen +
        ground_pen 
    ) * 0.1
    return fitness
