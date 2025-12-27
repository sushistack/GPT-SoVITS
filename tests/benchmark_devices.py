import os
import sys
import time
import subprocess

# Add project root
now_dir = os.getcwd()
sys.path.append(now_dir)

def run_inference(device_mode, fp32_mode="1"):
    env = os.environ.copy()
    env["DEVICE"] = device_mode
    env["FP32"] = fp32_mode
    # ROCm specific optimizations
    env["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
    env["MIOPEN_DEBUG_DISABLE_FIND_DB"] = "1"
    
    cli_script = os.path.join("GPT_SoVITS", "inference_cli.py")
    output_path = f"tests/output/bench_{device_mode}_fp32_{fp32_mode}.wav"
    
    command = [
        sys.executable, cli_script,
        "--version", "v4",
        "--ref_audio", "assets/tests/audios/jung-seoyun.mp3",
        "--ref_text", "놋지피티에 오신 것을 환영합니다.",
        "--ref_language", "ko",
        "--target_text", "안녕하세요. 반갑습니다. 오늘은 날씨가 정말 좋네요.",
        "--target_language", "ko",
        "--output_path", output_path
    ]
    
    print(f"\n{'='*50}")
    print(f">>> STARTING BENCHMARK: Device={device_mode.upper()} FP32={fp32_mode}")
    print(f"{'='*50}")
    
    start_time = time.time()
    # Use Popen to stream output in real-time
    process = subprocess.Popen(
        command, env=env, 
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, 
        text=True, encoding='utf-8', bufsize=1
    )
    
    for line in process.stdout:
        print(f"  [{device_mode.upper()}] {line.strip()}")
        
    process.wait()
    end_time = time.time()
    
    duration = end_time - start_time
    if process.returncode == 0:
        print(f"\n[SUCCESS] {device_mode.upper()} completed in {duration:.2f} seconds.")
        return duration
    else:
        print(f"\n[FAILED] {device_mode.upper()} with exit code {process.returncode}")
        return None

def main():
    os.makedirs("tests/output", exist_ok=True)
    
    results = {}
    
    # 1. CPU Mode
    results["CPU"] = run_inference("cpu")
    
    # 2. GPU Mode (FP32)
    results["GPU_FP32"] = run_inference("gpu", "1")
    
    # Summary
    print("\n" + "="*30)
    print("      BENCHMARK SUMMARY")
    print("="*30)
    for mode, duration in results.items():
        if duration:
            print(f"{mode:10}: {duration:6.2f}s")
    
    if results.get("CPU") and results.get("GPU_FP32"):
        speedup = results["CPU"] / results["GPU_FP32"]
        print(f"\nGPU Speedup: {speedup:.2f}x")
    print("="*30)

if __name__ == "__main__":
    main()
