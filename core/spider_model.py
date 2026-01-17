import numpy as np
from dataclasses import dataclass

# Body ellipse (matches MATLAB plot)
ELLIPSE_A = 1.5
ELLIPSE_B = 1.0

# Base leg headings: L1..L4 then R4..R1 (deg → rad)
LEFT_BASE  = np.deg2rad([45, 75, 105, 135])
RIGHT_BASE = np.deg2rad([-135, -105, -75, -45])
BASE_THETAS = np.concatenate([LEFT_BASE, RIGHT_BASE])

# Segment lengths (coxa, femur, tibia)
L_COXA, L_FEMUR, L_TIBIA = 1.2, 0.7, 1.0

# Nominal body height and stance pitch angles (empirically chosen)
BODY_HEIGHT = 1.33
STANCE_THETA2 = 0.55
STANCE_THETA3 = 0.75

# Joint limits (loose; adjust if you have official limits)
LIM_COXA  = (-np.deg2rad(110), np.deg2rad(110))
LIM_FEMUR = (-np.deg2rad(110), np.deg2rad(110))
LIM_TIBIA = (-np.deg2rad(110), np.deg2rad(110))


def forward_leg_kinematics2(base_pos, base_angle, thetas, seg_lengths,
                            add_base_to_coxa=True,
                            pitch_positive_is_down=True):
    """
    Python equivalent of MATLAB forward_leg_kinematics2:
      base_pos: (3,) xyz of leg base on ellipse
      base_angle: scalar, heading of the leg base around body
      thetas: [theta1, theta2, theta3]
      seg_lengths: [L_coxa, L_femur, L_tibia]
    Config:
      add_base_to_coxa: yaw = base_angle + theta1 (MATLAB plot does this)
      pitch_positive_is_down: if True, +theta2/+theta3 pitch toward -Z
    Returns (j1, j2, j3, j4): 4 points in world coords
    """
    theta1, theta2, theta3 = thetas
    Lc, Lf, Lt = seg_lengths

    # yaw of the leg plane
    yaw = base_angle + (theta1 if add_base_to_coxa else 0.0)

    # build leg-local frame
    z_up = np.array([0.0, 0.0, 1.0])
    x_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])         # outward from body
    y_axis = np.cross(z_up, x_axis); y_axis /= (np.linalg.norm(y_axis) + 1e-12)
    z_axis = np.cross(x_axis, y_axis)

    z_pitch_axis = -z_axis if pitch_positive_is_down else +z_axis

    j1 = np.asarray(base_pos, dtype=float)
    j2 = j1 + Lc * x_axis

    fem_dir = np.cos(theta2) * x_axis + np.sin(theta2) * z_pitch_axis
    j3 = j2 + Lf * fem_dir

    tib_dir = np.cos(theta2 + theta3) * x_axis + np.sin(theta2 + theta3) * z_pitch_axis
    j4 = j3 + Lt * tib_dir

    return j1, j2, j3, j4


@dataclass
class SpiderModel:
    ellipse_a: float = ELLIPSE_A
    ellipse_b: float = ELLIPSE_B
    l_coxa: float = L_COXA
    l_femur: float = L_FEMUR
    l_tibia: float = L_TIBIA
    ground_z: float = 0.0
    body_height: float = BODY_HEIGHT
    stance_theta2: float = STANCE_THETA2
    stance_theta3: float = STANCE_THETA3

    def base_pose(self) -> np.ndarray:
        x = self.ellipse_a * np.cos(BASE_THETAS)
        y = self.ellipse_b * np.sin(BASE_THETAS)
        z = np.full_like(x, self.body_height)
        return np.stack([x, y, z], axis=1)  # (8,3)

    def fk_leg(self, leg_idx: int, theta1: float, theta2: float, theta3: float):
        base = self.base_pose()[leg_idx]
        base_angle = BASE_THETAS[leg_idx]

        j1, j2, j3, j4 = forward_leg_kinematics2(
            base_pos=base,
            base_angle=base_angle,
            thetas=[theta1, theta2, theta3],
            seg_lengths=[self.l_coxa, self.l_femur, self.l_tibia],
            add_base_to_coxa=True,
            pitch_positive_is_down=True
        )
        return j4, [np.array(j1), np.array(j2), np.array(j3), np.array(j4)]

    def preferred_foot_radius(self) -> float:
        """Radius of a comfortable stance foot (used by fitness terms)."""
        foot, _ = self.fk_leg(
            leg_idx=0,
            theta1=0.0,
            theta2=self.stance_theta2,
            theta3=self.stance_theta3,
        )
        return float(np.hypot(foot[0], foot[1]))


__all__ = [
    "SpiderModel",
    "ELLIPSE_A", "ELLIPSE_B",
    "L_COXA", "L_FEMUR", "L_TIBIA",
    "BODY_HEIGHT", "STANCE_THETA2", "STANCE_THETA3",
    "LIM_COXA", "LIM_FEMUR", "LIM_TIBIA",
    "BASE_THETAS",
    "forward_leg_kinematics2",
]
