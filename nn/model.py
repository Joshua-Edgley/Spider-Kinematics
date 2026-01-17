import torch.nn as nn

class Pose_nn(nn.Module):
    """
    MLP model to predict next pose given last k frames

    - Input shape: (batch_size, k * 24) where k is number of past frames
    - Output shape: (batch_size, 24) predicted next frame joint angles

    This allows for autoregressive gait generation by feeding predicted 
    frames back into the network to produce full sequences.
    """
    def __init__(self, k=3):
        """
        Args: 
            k: number of past frames to use as input.
            Increasing k provides more context for prediction.

        Architecture:
            Linear layer:     24*k → 128
            ReLU activation:  introduces non-linearity
            Linear layer:     128 → 128
            ReLU activation
            Output layer:     128 → 24 (joint angles)
        """

        super().__init__()

        input_size = 24 * k # 24 angles per frame x k past frames

        # Sequential = layers applied in order
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 24)
        )

    def forward(self, x):
        """
        Forward pass through the network.
        PyTorch automatically tracks operations for backpropagation.

        Args: 
            x: input tensor of shape (batch_size, k * 24)

        Returns:
            Predicted next pose tensor of shape (batch_size, 24)
        """
        return self.net(x)
