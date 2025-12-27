import torch
from GPT_SoVITS.inference.pipeline import TTSPipeline

# Device Detection
device = "cuda" if torch.cuda.is_available() else "cpu"
is_half = device == "cuda" # Optimization for CUDA

# Initialize Pipeline
pipeline = TTSPipeline(device=device, is_half=is_half)

# Export functions for backward compatibility
get_tts_wav = pipeline.get_tts_wav
change_sovits_weights = pipeline.change_sovits_weights
change_gpt_weights = pipeline.change_gpt_weights
i18n = pipeline.i18n

if __name__ == "__main__":
    pass
