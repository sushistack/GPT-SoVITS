@echo off
:: AMD GPU Optimization Environment Variables for ROCm on Windows
:: 10.3.0 is the most stable override for a wide range of AMD GPUs.
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set HIP_VISIBLE_DEVICES=0
set TORCH_USE_HIP_DSA=1
echo [SUCCESS] AMD GPU Environment Variables Set (HSA_OVERRIDE_GFX_VERSION=10.3.0)
