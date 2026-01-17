# spider-kinematics

## Environment

This project requires **Python 3.11 or later (tested on 3.13.7)**

Windows 

```bash
python -m venv venv
venv/Scripts/activate
pip install -r requirements.txt
```

Mac / Linux 

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Part 1 – Genetic Algorithm Poses

Optimise a single static pose:

```bash
python main.py --pop 50 --gens 150
```

### Example Pose
<img src="example_outputs/ga_example_best_pose.png" alt="Example pose" width="300"/>

### Example of Loss Over Gens 
<img src="example_outputs/ga_example_loss_plot.png" alt="Example of Loss Over Gens" width="500"/>

Optimise a multi-frame gait, saving PNG frames (+ optional GIF):



```bash
python main.py --gait --frames 40 --pop 50 --gens 150 --gif
```

### Example of Gait (ontop/side) 
<img src="example_outputs/ga_example_gait_ontop.gif" alt="Example of Gait Ontop" width="300"/>
<img src="example_outputs/ga_example_gait_side.gif" alt="Example of Gait Side" width="300"/>

GA progress now prints inline updates per generation/frame so runs stay tidy.

The helper `docs/ga_overview.txt` summarises the algorithm design, genetic operators, chromosone encoding and fitness function. 

## Part 2 – Neural Network Joint Predictor

The NN learns to predict next leg positions from previous 'k' number of frames.

Run the following to train a new model based off of the datasets found within 'nn/':

```bash
python main.py --train
```

Run the following to test a pretrained model, trained using the datasets found within 'nn/test_gait_dataset':

```bash
python main.py --test
```

Outputs land in `outputs/`:

- 'nn_loss_plot.png' - Training and validation loss over epochs 
- 'trained_model.pt' - Saved weights of the best model produced during training 
- 'predicted_frames.npy' - Numpy file containing the predicted poses from testing 
- 'predicted_frames' - Individual PNG's of each predicted frame and a GIF of all PNG's

### Example of loss plot

<img src="example_outputs/nn_example_loss_plot.png" alt="Example nn loss plot" width="300"/>

### Example of predictions (60 predicted frames)

<img src="example_outputs/nn_example_predictions.gif" alt="Example nn predictions" width="300"/>


The helper `docs/nn_overview.txt` summarises architecture, data pipeline, and
hyperparameters for submission write-up.
