import os
import subprocess
import sys

def test_inference_cli():
    # Asset paths
    assets_dir = os.path.join(os.getcwd(), "assets", "tests")
    text_file = os.path.join(assets_dir, "texts", "jung-seoyun.txt")
    audio_file = os.path.join(assets_dir, "audios", "jung-seoyun.mp3")
    output_dir = os.path.join(os.getcwd(), "tests", "output")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Verify assets exist
    if not os.path.exists(text_file):
        print(f"Error: Text file not found at {text_file}")
        sys.exit(1)
    if not os.path.exists(audio_file):
        print(f"Error: Audio file not found at {audio_file}")
        sys.exit(1)

    # Read reference text
    with open(text_file, "r", encoding="utf-8") as f:
        ref_text_content = f.read().strip()
    
    print(f"Reference Text: {ref_text_content}")

    # Construct CLI command
    # Assuming running from project root
    cli_script = os.path.join("GPT_SoVITS", "inference_cli.py")
    
    command = [
        sys.executable, cli_script,
        "--version", "v4",
        "--ref_audio", audio_file,
        "--ref_text", ref_text_content,
        "--ref_language", "ko",
        "--target_text", "안녕하세요, 반갑습니다. 오늘은 날씨가 정말 좋네요.",
        "--target_language", "ko",
        "--output_path", output_dir
    ]
    
    print("Running command:", " ".join(command))
    
    # Run the command
    result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace')
    
    # Print stdout/stderr
    # Print stdout/stderr safely
    encoding = sys.stdout.encoding or 'utf-8'
    print("STDOUT:", result.stdout.encode(encoding, errors='replace').decode(encoding))
    print("STDERR:", result.stderr.encode(encoding, errors='replace').decode(encoding))
    
    if result.returncode == 0:
        print("Success!")
        output_wav = os.path.join(output_dir, "output.wav")
        if os.path.exists(output_wav):
            print(f"Output generated at: {output_wav}")
        else:
            print("Warning: Command succeeded but output file check failed (filename might differ).")
    else:
        print("Failed!")
        sys.exit(result.returncode)

if __name__ == "__main__":
    test_inference_cli()
