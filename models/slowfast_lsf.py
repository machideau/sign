import torch
import torch.nn as nn
from pytorchvideo.models.hub import slowfast_r50

def create_slowfast_model(num_classes: int, pre_trained: bool = True):
    """
    Create a SlowFast model for LSF recognition.
    
    Args:
        num_classes: Number of signs in the dataset.
        pre_trained: Whether to load weights pre-trained on Kinetics-400.
        
    Returns:
        nn.Module: The SlowFast model.
    """
    # Create the base SlowFast model
    # slowfast_r50 is a common robust choice
    model = slowfast_r50(pretrained=pre_trained)
    
    # The default slowfast_r50 has a projection layer with 400 classes (Kinetics)
    # We need to replace it with our own classification head.
    
    # In PyTorchVideo's SlowFast, the projection layer is model.blocks[-1].proj
    # It takes input from both pathways (usually 2048 + 256 = 2304 for R50)
    
    in_features = model.blocks[-1].proj.in_features
    model.blocks[-1].proj = nn.Linear(in_features, num_classes)
    
    return model

class SlowFastLSF(nn.Module):
    def __init__(self, num_classes: int, pre_trained: bool = True):
        super(SlowFastLSF, self).__init__()
        self.model = create_slowfast_model(num_classes, pre_trained)
        
    def forward(self, x):
        """
        x: A list of two tensors [slow_pathway, fast_pathway]
        Or a single tensor (C, T, H, W) which we will split.
        """
        # If x is a single tensor, we need to split it for SlowFast pathways
        # Slow pathway usually has lower frame rate (e.g., T/8)
        # Fast pathway has higher frame rate (e.g., T)
        
        if isinstance(x, torch.Tensor):
            # SlowFast_8x8_R50 expects:
            # Fast: 32 frames (T)
            # Slow: 8 frames (T/4)
            # Input x shape: (B, C, T, H, W)
            fast_pathway = x
            # Uniformly sample for slow pathway (e.g., 32 // 4 = 8)
            num_slow_frames = x.shape[2] // 4
            indices = torch.linspace(0, x.shape[2] - 1, num_slow_frames).long()
            slow_pathway = x[:, :, indices, :, :]
            x = [slow_pathway, fast_pathway]
            
        return self.model(x)

if __name__ == "__main__":
    # Test model creation
    num_classes = 100 # Example number of LSF signs
    model = SlowFastLSF(num_classes=num_classes)
    print(f"Model created with {num_classes} output classes.")
    
    # Dummy input (B, C, T, H, W)
    dummy_input = torch.randn(1, 3, 32, 224, 224)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
