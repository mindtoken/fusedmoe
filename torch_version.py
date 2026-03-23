import torch

# Print PyTorch version
print(f"PyTorch version: {torch.__version__}")

# Additional useful information
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU device: {torch.cuda.get_device_name(0)}")