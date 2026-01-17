"""
File: ga/gait_generator.py

Purpose:
    Create a gait sequence using of best poses found by running the genetic algorithm.

This function runs a genetic algorithm for multiple frames, collecting the best spider poses.

M33174 Artificial Intelligence — Part 1 (Genetic Algorithm)

"""

from __future__ import annotations
import numpy as np
import os
import sys
import time
import math
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from typing import Any, Tuple
from ga.runner import ConsoleGAReporter, run_genetic_algorithm
from ga.fitness_function import pose_fitness
from ga.encoding import clamp_pose


def _run_ga_frame(args: tuple[int, Any, int, int, int]) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Worker helper to optimise a single frame via GA."""
    frame_idx, model, pop, gens, seed = args

    def frame_fitness(pose: np.ndarray) -> float:
        return pose_fitness(model, pose)

    best_pose, best_hist, mean_hist = run_genetic_algorithm(
        frame_fitness,
        pop=pop,
        gens=gens,
        seed=seed,
        progress=None,
        report_every=None,
    )
    return frame_idx, clamp_pose(best_pose), best_hist, mean_hist


def generate_gait(
    model,
    n_frames: int = 20,
    pop: int = 50,
    gens: int = 40,
    seed: int = 0,
    *,
    progress_prefix: str | None = None,
    report_every: int | None = None,
    workers: int | None = None,
):
    
    """Create a gait sequence using of best poses found by running the genetic algorithm a number of times.
    
    For each frame index:
        - Run a fresh GA to minimise pose_fitness for a single pose
        - Take the best pose from that run as the frame for this index
        - Clamp the pose to joint limits 

    This results in a sequence of poses that can be visualised

    Args:
        model: SpiderModel instance with kinematics parameters
        n_frames: Number of frames (poses) to generate
        pop: Population size for genetic algorithm
        gens: Number of generations to run genetic algorithm
        seed: Random seed for reproducibility
        progress_prefix: Optional prefix for progress reporting
        report_every: Optional interval for reporting progress

    Returns:
        array of shape (n_frames, 24) containing best poses for each frame
        
    """
    frames: list[np.ndarray] = []
    stride = report_every if report_every is not None else (max(1, gens // 10) if gens > 0 else 1)
    pad = len(str(max(n_frames, 1)))
    max_workers = workers if workers is not None else min(n_frames, os.cpu_count() or 1)

    # Build a readable label for logging this frame's GA
    def label(idx: int) -> str:
        prefix = f"{progress_prefix} " if progress_prefix else ""
        return f"{prefix}frame {idx:0{pad}d}/{n_frames}"

    if max_workers <= 1:
        # Run an independent GA for each frame index    
        for frame_idx in range(n_frames):
            def frame_fitness(pose: np.ndarray) -> float:
                return pose_fitness(model, pose)

            #optional per-frame reporter
            reporter = ConsoleGAReporter(label=label(frame_idx + 1), report_every=stride) if stride else None
            best_pose, _, _ = run_genetic_algorithm(
                frame_fitness,
                pop=pop,
                gens=gens,
                seed=seed + frame_idx,
                progress=reporter,
                report_every=stride,
            )
            # Ensure the pose is clamped to valid join limits before storing 
            frames.append(clamp_pose(best_pose))
    else:
        frames = [None] * n_frames  # type: ignore[assignment]
        bar_size = 30
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _run_ga_frame,
                    (idx, model, pop, gens, seed + idx),
                )
                for idx in range(n_frames)
            ]
            completed = 0
            start_time = time.perf_counter()
            predicted_finish: float | None = None
            last_label = "--/--"
            last_best = float("nan")
            last_mean = float("nan")

            def render_line(eta_seconds: float | None):
                prefix = f"{progress_prefix} " if progress_prefix else ""
                ratio = completed / n_frames if n_frames else 1.0
                filled = int(bar_size * ratio)
                bar = "#" * filled + "-" * (bar_size - filled)
                eta_text = "--.-s"
                if eta_seconds is not None and math.isfinite(eta_seconds):
                    eta_text = f"{eta_seconds:5.1f}s"
                line = (
                    f"[GA] {prefix}[{bar}] frames {completed}/{n_frames} "
                    f"(frame {last_label} best={last_best:.4f} mean={last_mean:.4f}) "
                    f"ETA {eta_text}"
                )
                end = "\r" if completed < n_frames and sys.stdout.isatty() else "\n"
                print(line, end=end, flush=True)

            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                now = time.perf_counter()
                if not done:
                    eta = None if predicted_finish is None else max(predicted_finish - now, 0.0)
                    render_line(eta)
                    continue
                for fut in done:
                    now = time.perf_counter()
                    idx, pose, best_hist, mean_hist = fut.result()
                    frames[idx] = pose  # type: ignore[index]
                    completed += 1
                    final_best = float(best_hist[-1]) if len(best_hist) else float("nan")
                    final_mean = float(mean_hist[-1]) if len(mean_hist) else float("nan")
                    last_label = f"{idx+1:0{pad}d}/{n_frames}"
                    last_best = final_best
                    last_mean = final_mean
                    elapsed = now - start_time
                    avg_per_frame = elapsed / max(completed, 1)
                    predicted_finish = start_time + avg_per_frame * n_frames
                    eta = max(predicted_finish - now, 0.0) if predicted_finish else None
                    render_line(eta)
        frames = [np.array(frame) for frame in frames]  # type: ignore[arg-type]

    # Stack frames into a single array and return
    return np.stack(frames, axis=0)
