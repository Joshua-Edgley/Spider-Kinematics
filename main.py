from pathlib import Path
import numpy as np
from core.spider_model import SpiderModel
from ga.fitness_function import pose_fitness
from ga.runner import run_genetic_algorithm, ConsoleGAReporter
from ga.gait_generator import generate_gait
from viz.render3d import draw_pose, render_gait_frames
from nn.train import train
from nn.test import test
import argparse

def main():
    parser = argparse.ArgumentParser(description="Run GA for 3D spider pose optimisation.")

    # Defines the arguments for the Genetic Algorithm
    parser.add_argument("--pop", type=int, default=150)
    parser.add_argument("--gens", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true", help="Show the 3D result interactively")
    parser.add_argument("--plot_loss", action="store_true", help="Save a plot of fitness over generations to outputs directory")
    parser.add_argument("--gait", action="store_true", help="Optimise a walking gait sequence instead of a single pose")
    parser.add_argument("--frames", type=int, default=40, help="Number of frames when using --gait")
    parser.add_argument("--gif", action="store_true", help="Also write a GIF when using --gait")
    parser.add_argument("--render-workers", type=int, default=None, help="Max worker processes/threads for rendering PNG frames.")
    
    # Defines the arguments for the Neural Network
    parser.add_argument("--train", action="store_true", help="Train neural network to predict next joint angles in walking pattern.")
    parser.add_argument("--test", action="store_true", help="Test neural network to predict next joint angles in walking pattern.")

    args = parser.parse_args()

    # Creates an instance of the Spider Model
    # Defines an outputs folder to store results
    model = SpiderModel()
    outputs = Path("outputs")
    outputs.mkdir(exist_ok=True)

    # Trains the neural network if the --train argument is used
    if args.train:
        train('nn/datasets/gait_dataset', k=10, epochs=200, batch_size=64, lr=1e-4, out_dir="outputs")
        return
    
    # Runs the test function to generate predicted frames using the trained neural network
    if args.test:
        
        test()

        predicted = np.load('outputs/predicted_frames.npy')
        render_gait_frames(
                model,
                predicted,
                out_dir='outputs/predicted_frames',
                prefix="nn",
                make_gif=True,
            )
        
        return

    # If the --gait argument is used it first displays a summary of GA configuration
    # This includes the number of frames and generations per frame
    if args.gait:
        print(
            f"Running sequential GA gait with frames={args.frames}, "
            f"population={args.pop}, generations/frame={args.gens}..."
        )

        # Calls generate_gait() to create a gait sequence
        # Returns an array of joint angles for all frames
        gait = generate_gait(
            model,
            n_frames=args.frames,
            pop=args.pop,
            gens=args.gens,
            seed=args.seed,
            progress_prefix="gait",
        )

        # Saves the optimised gait sequence as a file called gait.npy
        # Specifies the output location for rendered frames 
        # Sets up two viewpoints, one from the side and one a top-down view
        gait_path = outputs / "gait.npy"
        np.save(gait_path, gait)
        frame_dir = outputs / "gait_frames"
        views = [
            {"prefix": "gait_side", "elev": 30, "azim": 45},
            {"prefix": "gait_ontop", "elev": 90, "azim": -90},
        ]

        # Renders each frame in the gait sequence from both viewpoints
        # Saves the png frames and create a gif if the --gif argument was used
        for view in views:
            render_gait_frames(
                model,
                gait,
                out_dir=str(frame_dir),
                prefix=view["prefix"],
                make_gif=args.gif,
                elev=view["elev"],
                azim=view["azim"],
            )

        # Displays a message to confirm that the gait angles and png frames have been saved
        # Displays an additional message if the --gif argument was used to confirm the gif was saved
        # Displays the first pose if the --plot argument was used
        print(f"Wrote gait angles to {gait_path}")
        print(f"Saved PNG frames in {frame_dir}")
        if args.gif:
            print(f"GIF written alongside frames if imageio is available.")
        if args.plot:
            draw_pose(model, gait[0], show=True)
        return


    #Takes a pose and evaluates the fitness of the pose using the pose_fitness function
    fit_fn = lambda pose: pose_fitness(model, pose)

    # Displays a summary of the setup for the GA - includes the population size and the amount of generations
    print(f"Running GA with population={args.pop}, generations={args.gens}...")

    # Determines how often progress updates should be shown to the user and displays these updates
    report_stride = max(1, args.gens // 10) if args.gens > 0 else 1
    reporter = ConsoleGAReporter(label="pose", report_every=report_stride)

    # This section runs the Genetic Algorithm for single pose optimisation to get the best possible pose for the spider model
    best, best_hist, mean_hist = run_genetic_algorithm(
        fit_fn,
        pop=args.pop,
        gens=args.gens,
        seed=args.seed,
        progress=reporter,
        report_every=report_stride,
        plot_loss=args.plot_loss
    )

    # Saves the outputs of the GA by saving the best pose (best_pose.npy) and the fitness record of the ebst individual(fitness_best.csv and fitness_mean.csv)
    np.save(outputs / "best_pose.npy", best)
    np.savetxt(outputs / "fitness_best.csv", best_hist, delimiter=",")
    np.savetxt(outputs / "fitness_mean.csv", mean_hist, delimiter=",")

    # Displays the best fitness score and creates a visualisation of the spider in the best pose
    # Informs the user of the location the best pose and fitness logs have been saved to
    print(f"Best fitness: {best_hist[-1]:.4f}")
    draw_pose(model, best, save_path=str(outputs / "best_pose.png"), show=args.plot)
    print("Saved best pose and fitness logs in ./outputs/")

if __name__ == "__main__":
    main()
