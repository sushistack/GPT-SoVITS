import argparse
import os
import sys
import soundfile as sf
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Add project root to sys.path
now_dir = os.getcwd()
sys.path.append(now_dir)
sys.path.append(os.path.join(now_dir, "GPT_SoVITS"))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
from tools.i18n.i18n import I18nAuto

i18n = I18nAuto()

# Model Paths Mapping
MODEL_VERSIONS = {
    "v1": {
        "gpt": "GPT_SoVITS/pretrained_models/s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt",
        "sovits": "GPT_SoVITS/pretrained_models/s2G488k.pth",
    },
    "v2": {
        "gpt": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
        "sovits": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
    },
    "v2Pro": {
        "gpt": "GPT_SoVITS/pretrained_models/s1v3.ckpt", # v2Pro uses s1v3 (shared)
        "sovits": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
    },
    "v2ProPlus": {
        "gpt": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "sovits": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
    },
    "v3": {
        "gpt": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "sovits": "GPT_SoVITS/pretrained_models/s2Gv3.pth",
    },
    "v4": {
        "gpt": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
        "sovits": "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth",
    },
}

def main():
    parser = argparse.ArgumentParser(description="GPT-SoVITS CLI Tool")

    # Model Configuration
    parser.add_argument("--version", choices=MODEL_VERSIONS.keys(), default="v4", help="Model version to use (default: v4)")
    parser.add_argument("--gpt_model", help="Path to GPT model (.ckpt). Overrides version default.")
    parser.add_argument("--sovits_model", help="Path to SoVITS model (.pth). Overrides version default.")
    parser.add_argument("--config", default="GPT_SoVITS/configs/tts_infer.yaml", help="Path to TTS config file")

    # Input/Output
    parser.add_argument("--ref_audio", required=True, help="Reference audio path")
    parser.add_argument("--ref_text", required=True, help="Reference audio text content")
    parser.add_argument("--ref_language", required=True, choices=["en", "ja", "ko"], help="Reference audio language")
    parser.add_argument("--target_text", required=True, help="Target text to synthesize")
    parser.add_argument("--target_language", required=True, choices=["en", "ja", "ko", "auto"], help="Target text language")
    parser.add_argument("--output_path", required=True, help="Path to save output audio")

    # Inference Parameters
    parser.add_argument("--speed_factor", type=float, default=1.0, help="Speed factor (default: 1.0)")
    parser.add_argument("--top_k", type=int, default=15, help="Top K (default: 15)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Top P (default: 1.0)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature (default: 1.0)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument("--text_split_method", default="cut5", help="Text split method (default: cut5)")
    
    args = parser.parse_args()

    # Determine Models
    gpt_path = args.gpt_model
    sovits_path = args.sovits_model

    if not gpt_path or not sovits_path:
        defaults = MODEL_VERSIONS.get(args.version)
        if not defaults:
            print(f"Error: Unknown version {args.version}")
            sys.exit(1)
        
        if not gpt_path:
            gpt_path = defaults["gpt"]
        if not sovits_path:
            sovits_path = defaults["sovits"]

    # Normalize languages
    # User specified mappings:
    # ko (ref) -> ko
    # ko (target) -> auto
    
    # General mapping for common codes
    code_to_name = { "en": "en", "ja": "ja", "ko": "ko", "auto": "auto" }

    ref_lang = code_to_name.get(args.ref_language, args.ref_language)
    
    # Specific override for target 'ko' -> 'auto' (Multilingual Mix)
    if args.target_language == "ko":
        target_lang = "auto"
    else:
        target_lang = code_to_name.get(args.target_language, args.target_language)

    # Initialize TTS Pipeline
    print(f"Loading models ({args.version} template)...")
    print(f"GPT Model: {gpt_path}")
    print(f"SoVITS Model: {sovits_path}")

    if not os.path.exists(gpt_path):
        print(f"Error: GPT model not found at {gpt_path}")
        print("Please run 'python download_models.py' or check your paths.")
        sys.exit(1)
    if not os.path.exists(sovits_path):
        print(f"Error: SoVITS model not found at {sovits_path}")
        print("Please run 'python download_models.py' or check your paths.")
        sys.exit(1)

    try:
        # Load Config
        tts_config = TTS_Config(args.config)
        
        # Override weights from CLI
        tts_config.t2s_weights_path = gpt_path
        tts_config.vits_weights_path = sovits_path
        
        # Initialize Pipeline
        tts_pipeline = TTS(tts_config)
        print(f"Supported Languages: {tts_pipeline.configs.languages}")
        
        # Run Inference
        print("Synthesizing...")
        
        inputs = {
            "text": args.target_text,
            "text_lang": target_lang,
            "ref_audio_path": args.ref_audio,
            "prompt_text": args.ref_text,
            "prompt_lang": ref_lang,
            "top_k": 5,
            "top_p": 1,
            "temperature": 1,
            "text_split_method": "cut5",
            "batch_size": 1,
            "speed_factor": args.speed_factor,
            "parallel_infer": False, # Disable parallel inference for stability
            "split_bucket": True,
            "return_fragment": False,
            "fragment_interval": 0.3,
            "seed": -1,
            "repetition_penalty": 1.35,
        }

        # The pipeline yields generators, we need to consume them
        output_generator = tts_pipeline.run(inputs)
        
        # Get the first result (since we are not streaming/fragmenting typically for CLI file save)
        # However, run() yields (sampling_rate, audio_data)
        
        if output_generator:
            sampling_rate, audio_data = next(output_generator)
            
            # Save output
            output_file = args.output_path
            if os.path.isdir(output_file):
                 output_file = os.path.join(output_file, "output.wav")
            
            sf.write(output_file, audio_data, sampling_rate)
            print(f"Successfully saved audio to: {output_file}")
        else:
            print("Error: No audio generated.")
            sys.exit(1)

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
