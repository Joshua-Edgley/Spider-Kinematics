"""
File: nn/train.py
Purpose:
    Train a neural network to predict the next spider pose given the last k poses.

    1) Loads a dataset of gait sequences generated in 'dataset.py'
    2) Split dataset into training and validation sets
    3) Trains the the simple MLP (found in 'nn/model.py') to minimize MSE loss between predicted and actual next poses.
    4) Saves the best model and training/validation loss plot.

M33174 Artificial Intelligence — Part 2 (Neural Networks)
"""



import os
import torch
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from nn.dataset import SequencePoseDataset
from nn.model import Pose_nn

def train(npy_dir, k=10, epochs=200, batch_size=64, lr=1e-3, val_split=0.2, out_dir="outputs/"):


    """

        Train a neural network to predict the next spider pose given the last k poses.
        
        Args: 
            npy_dir: Directory containing .npy gait sequence files
            k: number of past frames to use as input.
            epochs: number of training epochs
            batch_size: training batch size
            lr: learning rate for Adam optimizer
            val_split: fraction of dataset to use for validation
            out_dir: directory to save trained model and loss plot
         
        Returns:
            model: trained Pose_nn model
            best_model_path: path to saved best model weights
        """

    os.makedirs(out_dir, exist_ok=True)

    # Load dataset 
    dataset = SequencePoseDataset(npy_dir, k=k)

    # Split dataset into training and validation sets
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_data, val_data = random_split(dataset, [train_size, val_size])

    # Wrap subsets in DataLoaders - automaticallly bacthes and shuffles data (sequence of k frames) to improve generalisation during training
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    # Instantiate model using the model architecture in model.py (a PyTorch nn.Module)
    model = Pose_nn(k=k)

    # Add optimizer and loss function (PyTorch built-ins)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    # arrays to track training/validation loss over epochs
    train_losses, val_losses = [], []

    best_val_loss = float('inf')
    best_model_path = os.path.join(out_dir, "trained_model.pt")

    #Training loop
    for epoch in range(epochs):
        
        model.train() # Tells PyTorch we are in training mode 
        train_loss = 0.0


        for X, y in train_loader:

            # Convert numpy arrays to torch tensors - correct dtype for model training
            X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

            #forward pass + backward pass + optimization step
            pred = model(X)
            loss = loss_fn(pred, y)     # compute MSE loss
            optimizer.zero_grad()       # reset gradients from previous batch
            loss.backward()             # backpropagate to compute gradients
            optimizer.step()            # update model weights based on gradients
            train_loss += loss.item()   # accumulate loss for reporting

        # Validation
        model.eval() # set model to evaluation mode 
        val_loss = 0.0
        with torch.no_grad(): # turn off gradient tracking to speed up validation
            for X, y in val_loader:
                X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
                
                pred = model(X) # forward pass 
                val_loss += loss_fn(pred, y).item()

        # Store average losses for this epoch
        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss / len(val_loader))

        # Save best model based on validation loss
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            torch.save(model.state_dict(), best_model_path)

        # Print progress every 20 epochs
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: train_loss={train_losses[-1]:.6f}, val_loss={val_losses[-1]:.6f}")

    # Save loss plot
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('NN Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "nn_loss_plot.png"))
    plt.close()
    print(f"Loss plot saved to {os.path.join(out_dir, 'nn_loss_plot.png')}")
    print(f"Best model saved to {best_model_path}")

    return model, best_model_path
