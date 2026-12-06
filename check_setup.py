# check_setup.py - confirms the environment works before we build anything.
import sys

import cv2
import torch

print("Python :", sys.version.split()[0])
print("Torch  :", torch.__version__)
print("OpenCV :", cv2.__version__)
print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    x = torch.ones(3, device="mps")
    print("GPU test:", (x * 2).cpu().tolist())
