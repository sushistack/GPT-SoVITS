import sys
import torch
import time
import soundfile
import librosa
import huggingface_hub

print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print(f"ROCm Version: {getattr(torch.version, 'hip', 'N/A')}")
print(f"CUDA Available (ROCm): {torch.cuda.is_available()}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    
    # Benchmarking GPU Compute
    print("Running GPU Compute Benchmark (MatMul)...")
    x = torch.randn(2000, 2000).to(device)
    # Warmup
    _ = torch.matmul(x, x)
    torch.cuda.synchronize()
    
    start = time.time()
    for _ in range(100):
        y = torch.matmul(x, x)
    torch.cuda.synchronize()
    end = time.time()
    print(f"100 MatMul (2000x2000) Time: {end - start:.4f}s (Confirmed GPU Compute)")
else:
    print("GPU NOT AVAILABLE - Falling back to CPU")

print("Soundfile imported successfully.")
print("Librosa imported successfully.")
print("HuggingFace Hub imported successfully.")
