"""
File: nn/test.py
Purpose:
    Test a neural network to predict the next spider pose given the last 'k' poses.

    1) Loads a trained model from 'train.py'
    2) Uses the model to predict a sequence of spider poses given an initial sequence
    3) Saves the predicted sequence to a .npy file for further analysis/visualisation

M33174 Artificial Intelligence — Part 2 (Neural Networks)
"""

import os
import numpy as np
import torch
from nn.model import Pose_nn
from nn.train import train  

def predict_next_frame(model, last_k_frames):

    """Predict the next spider pose given the last k frames using the trained model.
        args:
            model: trained Pose_nn model
            last_k_frames: numpy array of shape (k, 24) representing the last k frames
        returns:
            next_frame: numpy array of shape (24,) representing the predicted next frame
    """

    model.eval() # set model to evaluation mode for inference
    with torch.no_grad(): # turn off gradient tracking for inference - improves speed and reduces memory usage

        # flatten last k frames and convert to tensor
        x = last_k_frames.reshape(1, -1).astype(np.float32)

        # convert to torch tensor and predict
        x = torch.tensor(x, dtype=torch.float32)
        pred = model(x)

        #return predicted frame as numpy array
        return pred.numpy().reshape(-1)

def test():

    """Test the trained model by predicting a sequence of spider poses."""

    # directory containing test gait dataset and output path for predictions
    test_dataset_dir = "nn/datasets/test_gait_dataset"
    pred_output_path = "outputs/predicted_frames.npy"

    # numer of past frames to use and number of frames to predict
    k_frames = 10

    # number of frames to predict
    num_predict = 60

    # Load best model
    model = Pose_nn(k=k_frames)
    model.load_state_dict(torch.load('nn/trained_model.pt'))

    # Load example sequence
    example_seq = np.load(os.path.join(test_dataset_dir, "gait_000.npy"))

    # take first k frames as initial input
    current_input = example_seq[:k_frames].copy()

    predicted_frames = []

    # Predict frames one by one autoregressively
    for _ in range(num_predict):

        # predict next frame and add to input sequence
        next_frame = predict_next_frame(model, current_input)
        predicted_frames.append(next_frame)

        # update current input by removing oldest frame and adding predicted frame
        current_input = np.vstack([current_input[1:], next_frame])

    # convert to numpy array and save predictions
    predicted_frames = np.array(predicted_frames, dtype=np.float32)
    np.save(pred_output_path, predicted_frames)


    print(f"Saved {num_predict} predicted frames to {pred_output_path}")
