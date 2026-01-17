Neural Network Overview (Part 2 Coursework)
-------------------------------------------
! - The discussed files below can be found within 'nn/'

This part implements a small feed-foward network (MLP) that predicts the next spider pose based on the previous 'k' frames. The model uses ReLU activations, MSE loss, as well as the Adam optimizer during training. Training converges smoothly with clear generalisation, shown through visualisations.

Model Architecture
------------
- A multi-layer perceptron (MLP) to predict the next spider pose based on the previous 'k' frames.
- Input shape: 24 * k (k previous frames, each frame being 24 joint angles). Multiple frames allows the network to capture the current motion of the legs (moving together/apart), which improves the accuracy of the predicted pose and allows the network to learn a pattern of walking.
- Output shape: 24 (the predicted pose/next frame of joint angles). Provides a complete next frame, allowing autoregressive predictions during testing, where each newly predicted frame can be fed back as input of the next prediction.
- Layers: 3 linear layers (Input Shape -> 128 -> 128 -> Output Shape) with ReLU activations (implemented using PyTorch). Each linear layer performs weighted sums of inputs, followed by adding a bias. Transforming the joint data into a high-level representation. The ReLU activation layers introduce non-linearity, enabling the network to create complex patterns beyond simple linear relationships - suitable for a non-linear prediction like the next leg position.  
- Depth: The network is sufficiently small (only 3 layers), as this is all that is needed for this regression task, while avoiding unnecessary complexity to prevent overfitting and keeping training efficient.

Activation and Loss functions 
------------
- Activation: ReLU for hidden layers and it introduces non-linear relationships between joint angles accross frames. For the spider gait, the movement of each leg depends on the motion of other legs, in a non-linear way (legs moving together/apart). ReLU ensures relationships between previous leg positions are learned effectively.
- Loss function: Mean squared error is suitable for continuous joint angle regression. MSE penalises the squared difference between predicted and target joint angles, which is a direct measure of how accurate each prediction is. In our case, joint prediction accuracy is vital in ensuring predicted poses are a valid poses as well as a smooth, logical transition from previous frames.

Training method and Learning rate 
------------
- Optimizer: Adam (Implemented using PyTorch) adapts the learning rates for each parameter using the gradient history, allowing faster convergance, which is suitable for learning the complex, non-linear relationships between previous frames and the next spider pose.
- Batch Size: Set at by 64 default as this value yields the best results, in terms of loss and convergance speed, for the dataset size.
- Learning Rate: 1e-3, similar jutification as batch size, allowed stable learning while preventing overshooting the minima.
- Data Split: 80/20 train/validation split. Allows for monitoring of generalisation performance during training, allowing overfitting to be detected, enusuring the model performs well during inference.

Backpropagation and Convergence
------------
- Backpropagation: Pytorch's auto gradient descent system is used to implement backpropergation and update weights. Using 'loss.backward()' automatically traverses the network in reverse (propergating backwards),  computing the gradients of loss, using the chain rule, with respect to each model parameter, which is then used by the optmizer (Adam) to update weights.
- Convergence: Training and validation loss decrease over epochs, demonstrating convergence. E.g.

| Epoch | Train Loss | Validation Loss |
|-------|------------|-----------------|
| 0     | 0.226844   | 0.217585        |
| 20    | 0.006999   | 0.006702        |
| 40    | 0.001927   | 0.001738        |
| 60    | 0.000890   | 0.000853        |
| 80    | 0.000859   | 0.000826        |
| 100   | 0.000837   | 0.000809        |
| 120   | 0.000818   | 0.000792        |
| 140   | 0.000795   | 0.000774        |
| 160   | 0.000774   | 0.000753        |
| 180   | 0.000751   | 0.000734        | 

- Best Model: The best model is saved at the epoch with the lowest val loss
- Loss Plots: Loss plots show convergence (see 'example_outputs/nn_example_loss_plot'), indicating the network learned the mapping from previous frames to a new pose 


Data Handling & Input/Output Format
------------
- Datasets: 
     - Firstly, the GA (from part 1) was used to produce a dataset of 300 random valid poses (nn/datasets/pose_dataset.npy) 
     - From those 300 poses, two were chosen to be the range of motion for the spider walking (specifically, element 280 and 38). Linear interploation was used to generate smooth transistions of poses, creating sequences like so: start pose -> end pose -> start pose (one full walking cycle). In order to artificially increase the dataset size, small random variations were added to the interploated frames, prodcuing slightly different sequneces, resulting in a dataset size of 1000 samples (50 sequences of 20 frames). Each sample being a different pose. (nn/datasets/gait_dataset).
     - Lastly, a test set was created using the same logic as above, for 5 sequnces, each with 20 frames. (nn/datasets/test_gait_dataset)
- Inputs: K number of previous frames (k * 24), from the datasets, into a single vector
- Outputs: A single frames (24 joint angles)

Performance Visualization
------------

- See 'example_outputs':
     - 'nn_example_loss_plot.png': Shows the loss over epochs when training the model on the 'gait_dataset'
     - 'nn_example_predictions.gif': Example of 60 predictions, using 'test_gait_dataset/gait_000.npy, with 10 'k' frames (previous frames during training and testing) 

Explanation and Justification
------------

- Explanation of usage can be found within the 'spider-kinematics/README.md' 
- Multi-layerd perceptron vs. other models: sufficeint for regression problem
- k-frames captures tempral dependencies between poses
- Gaussian noise: prevents model from overfittinf and encourages smooth predictions

