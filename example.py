import torch

from src.model import ARUNet


model = ARUNet()
x = torch.randn(1, 1, 256, 512)
extra = torch.randn(1, 2)
out = model(x, extra)
print(out.shape)
