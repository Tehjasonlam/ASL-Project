import torch
import torch.nn as nn

class X3DModel(nn.Module):
    def __init__(self, num_classes=2731, model_name='x3d_m', pretrained=True):
        super(X3DModel, self).__init__()
        # Load the X3D model using torch.hub
        self.model = torch.hub.load('facebookresearch/pytorchvideo', model_name, pretrained=pretrained)
        
        # Replace the classifier head to match the number of classes
        in_features = self.model.blocks[-1].proj.in_features
        self.model.blocks[-1].proj = nn.Linear(in_features, num_classes)
        
    def forward(self, x):
        # X3D expects input shape: (batch, channels, frames, height, width)
        return self.model(x)