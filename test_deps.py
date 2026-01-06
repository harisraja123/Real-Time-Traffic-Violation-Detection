# Save as test_deps.py
import sys
import traceback
try:
    import cv2
    import numpy
    import sklearn
    import skimage
    import scipy
    import torch
    import torchvision
    import ikomia
    import deep_sort_realtime
    import sahi
    import shapely
    import seaborn
    import pandas
    import matplotlib
    import wget
    print("All dependencies imported successfully!")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Torchvision version: {torchvision.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Device: {torch.cuda.get_device_name(0)}")
except Exception as e:
    print(f"Error importing dependencies: {e}")
    traceback.print_exc(file=sys.stdout)