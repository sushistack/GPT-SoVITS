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

from GPT_SoVITS.tts import change_gpt_weights, change_sovits_weights, get_tts_wav, i18n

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
        "gpt": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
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
    parser.add_argument("--version", choices=MODEL_VERSIONS.keys(), default="v4", help="Model version (default: v4)")
    parser.add_argument("--gpt_model", help="Path to GPT model. Overrides version default.")
    parser.add_argument("--sovits_model", help="Path to SoVITS model. Overrides version default.")

    # Input/Output
    parser.add_argument("--ref_audio", required=True, help="Reference audio path")
    parser.add_argument("--ref_text", required=True, help="Reference audio text")
    parser.add_argument("--ref_language", required=True, choices=["en", "ja", "ko", "zh"], help="Reference language")
    parser.add_argument("--target_text", required=True, help="Target text")
    parser.add_argument("--target_language", required=True, choices=["en", "ja", "ko", "zh", "auto"], help="Target language")
    parser.add_argument("--output_path", required=True, help="Output path (directory or file)")

    # Inference Parameters
    parser.add_argument("--speed_factor", type=float, default=1.0, help="Speed factor (default: 1.0)")
    parser.add_argument("--top_k", type=int, default=15, help="Top K (default: 15)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Top P (default: 1.0)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature (default: 1.0)")
    parser.add_argument("--text_split_method", default="cut5", help="Split method (cut1-cut5)")
    
    args = parser.parse_args()

    # Determine Model Paths
    gpt_path = args.gpt_model or MODEL_VERSIONS[args.version]["gpt"]
    sovits_path = args.sovits_model or MODEL_VERSIONS[args.version]["sovits"]

    # Language Mapping for get_tts_wav
    lang_map = {
        "en": i18n("영어"),
        "ja": i18n("일본어"),
        "ko": i18n("한국어"),
        "zh": i18n("중국어"),
        "auto": i18n("다국어 혼합")
    }

    # "ko" target defaults to "auto" in GSV for better multilingual handling if needed
    target_lang_key = "auto" if args.target_language == "ko" else args.target_language

    print(f"Loading weights...")
    print(f"GPT: {gpt_path}")
    print(f"SoVITS: {sovits_path}")

    try:
        change_gpt_weights(gpt_path)
        change_sovits_weights(sovits_path)

        print("Synthesizing...")
        
        # Split method mapping
        split_map = {
            "cut1": i18n("4문장마다 자르기"),
            "cut2": i18n("50자마다 자르기"),
            "cut3": i18n("중국어 마침표(。) 기준 자르기"),
            "cut4": i18n("영어 마침표(.) 기준 자르기"),
            "cut5": i18n("문장 부호 기준 자르기"),
        }
        how_to_cut = split_map.get(args.text_split_method, i18n("자르지 않음"))

        output_generator = get_tts_wav(
            ref_wav_path=args.ref_audio,
            prompt_text=args.ref_text,
            prompt_language=lang_map.get(args.ref_language, args.ref_language),
            text=args.target_text,
            text_language=lang_map.get(target_lang_key, target_lang_key),
            how_to_cut=how_to_cut,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.temperature,
            speed=args.speed_factor,
        )

        # Consume generator and save result
        result_list = list(output_generator)
        if result_list:
            sampling_rate, audio_data = result_list[-1]
            output_file = args.output_path
            if os.path.isdir(output_file):
                output_file = os.path.join(output_file, "output.wav")
            
            sf.write(output_file, audio_data, sampling_rate)
            print(f"Successfully saved audio to: {output_file}")
        else:
            print("Error: No audio generated.")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
