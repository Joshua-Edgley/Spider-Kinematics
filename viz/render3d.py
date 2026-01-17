"""
File: viz/render3d.py
Purpose:
    3D rendering utilities for spider poses and gait sequences.
    These functions are used to:
    - Visualise individual spider poses in 3D
    - Debug foward kinematics
    - Export gait sequences as image frames or GIFs

Notes:
    - Uses matplotlib in non-interactive "Agg" mode by default for compatibility.
    - draw_pose() renders a single frame.
    - rednder_gait_frames() exports an entire gait as PNGs and optionally a GIF.

M33174 Artificial Intelligence — Part 1 (Genetic Algorithm)
"""

import os, numpy as np, matplotlib
# Ensure a non-interactive backend when running in environments without display
if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed


def draw_pose(model, pose24, save_path=None, show=False, elev=30, azim=45, gait=False, frame_idx=1, n_frames=1):
    """Render a single pose; optionally write it to disk or show it.
    Args:
        model: SpiderModel providing kinematics
        pose24: (24,) joint angle array
        save_path: If given, write figure to this path
        show: If True, attempt to display the figure interactively in a matplotlib window
        elev: Elevation angle for 3D view
        azim: Azimuth angle for 3D view
        gait: If True, annotate frame number for gait visualisation
        frame_idx, n_frames: Current frame index and total frames, displayed if gait=True

    Purpose:
        Used to visually inspect whether a pose is plausible:
            - Feet placement on ground 
            - Leg reach & balance
            - Symmetry and stability
            - Joint continuity during GA debugging
    """

    # Set up figure and 3D axis
    fig = plt.figure(figsize=(6, 6), dpi=140)
    ax = fig.add_subplot(111, projection="3d")

    # Draw body ellipse
    t = np.linspace(0, 2*np.pi, 200)
    bx = model.ellipse_a * np.cos(t)
    by = model.ellipse_b * np.sin(t)
    bz = np.zeros_like(bx) + model.body_height
    ax.plot(bx, by, bz, "k-", lw=2)
    ax.plot([model.ellipse_a + 0.2], [0], [model.body_height], "r^", ms=8)

    # Draw each leg using FK
    for li in range(8):
        # Extract join angles for this leg
        a, b, c = pose24[3*li:3*li+3]
       
       # Forward kinematics -> 4 joint positions
        _, joints = model.fk_leg(li, a, b, c)
        J = np.stack(joints, axis=0)

        # Plot leg skeleton and foot marker
        ax.plot(J[:, 0], J[:, 1], J[:, 2], lw=2)
        ax.scatter(J[-1, 0], J[-1, 1], J[-1, 2], c="r", s=20)

    # ground plane 
    gx = np.linspace(-4, 4, 2); gy = np.linspace(-4, 4, 2)
    GX, GY = np.meshgrid(gx, gy)
    GZ = np.zeros_like(GX) + model.ground_z
    ax.plot_surface(GX, GY, GZ, alpha=0.12, color="gray", edgecolor="none")

    # Axis settings & camera view
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_zlim(-2, 2)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title("Spider Pose Visualiser")

    # Optional frame label for gait rendering
    if gait:
        fig.text(0.5, 0.92, f"Frame: {frame_idx}/{n_frames}", ha="center", fontsize=10, color="gray")
    ax.view_init(elev=elev, azim=azim)

    # Save to disk if requested
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"[viz] saved figure → {save_path}")

    # Only attempt interactive show if backend supports it
    if show:
        try:
            plt.show()
        except Exception as e:
            print(f"[viz] backend is non-interactive; skipping show() ({e})")

    plt.close(fig)


def _render_frame_task(args):
    """Helper so ProcessPool can render frames without shared state."""
    (model, pose, out_dir, prefix, idx, n_frames, elev, azim) = args
    fname = f"{prefix}_{idx:03d}.png"
    fpath = os.path.join(out_dir, fname)
    draw_pose(
        model,
        pose,
        save_path=fpath,
        show=False,
        elev=elev,
        azim=azim,
        gait=True,
        frame_idx=idx + 1,
        n_frames=n_frames,
    )
    return idx, fpath


def render_gait_frames(model, gait, out_dir, prefix="frame", make_gif=False, fps=10, elev=30, azim=45, workers=None, use_processes=True):
    """Write each pose in a trajectory to disk and, if asked, a GIF."""
    os.makedirs(out_dir, exist_ok=True)
    n_frames = len(gait)
    if n_frames == 0:
        return []

    auto_workers = min(8, (os.cpu_count() or 1))
    max_workers = max(1, workers or auto_workers)
    frame_paths: list[str] = ["" for _ in range(n_frames)]

    def _render(idx_pose):
        idx, pose = idx_pose
        fname = f"{prefix}_{idx:03d}.png"
        fpath = os.path.join(out_dir, fname)
        draw_pose(
            model,
            pose,
            save_path=fpath,
            show=False,
            elev=elev,
            azim=azim,
            gait=True,
            frame_idx=idx + 1,
            n_frames=n_frames,
        )
        return idx, fpath

    if max_workers == 1 or n_frames == 1:
        for idx_pose in enumerate(gait):
            idx, fpath = _render(idx_pose)
            frame_paths[idx] = fpath
    else:
        # Parallel rendering improves throughput when writing many frames.
        executor_cls = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
        try:
            with executor_cls(max_workers=max_workers) as executor:
                if executor_cls is ProcessPoolExecutor:
                    futs = [
                        executor.submit(
                            _render_frame_task,
                            (model, pose, out_dir, prefix, idx, n_frames, elev, azim),
                        )
                        for idx, pose in enumerate(gait)
                    ]
                else:
                    futs = [executor.submit(_render, args) for args in enumerate(gait)]
                for fut in as_completed(futs):
                    idx, fpath = fut.result()
                    frame_paths[idx] = fpath
        except Exception as exc:
            print(f"[viz] parallel render failed ({exc}); falling back to sequential.")
            for idx_pose in enumerate(gait):
                idx, fpath = _render(idx_pose)
                frame_paths[idx] = fpath

    # Compile frames into a GIF if requested
    if make_gif and frame_paths:
        try:
            import imageio
        except ImportError as exc:
            print(f"[viz] imageio not available, skipping GIF export ({exc})")
        else:
            frames = [imageio.imread(path) for path in frame_paths]
            gif_path = os.path.join(out_dir, f"{prefix}.gif")
            imageio.mimsave(gif_path, frames, fps=fps)
            print(f"[viz] saved GIF → {gif_path}")

    return frame_paths
