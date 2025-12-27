import os
import sys
import argparse
import requests
import zipfile
import tarfile
import shutil
from tqdm import tqdm

def download_file(url, out_file):
    print(f"Downloading {url} to {out_file}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024
        
        with open(out_file, 'wb') as f, tqdm(total=total_size, unit='iB', unit_scale=True) as t:
            for data in response.iter_content(block_size):
                t.update(len(data))
                f.write(data)
        print("Download complete.")
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        if os.path.exists(out_file):
            os.remove(out_file)
        return False

def unzip_file(zip_path, extract_to):
    print(f"Extracting {zip_path} to {extract_to}...")
    try:
        if zip_path.endswith(".tar.gz"):
            with tarfile.open(zip_path, "r:gz") as tar:
                tar.extractall(path=extract_to)
        elif zip_path.endswith(".zip"):
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        print("Extraction complete.")
        os.remove(zip_path)
    except Exception as e:
        print(f"Error extracting {zip_path}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Download GPT-SoVITS models")
    parser.add_argument("--source", default="HF", choices=["HF", "HF-Mirror", "ModelScope"], help="Download source")
    parser.add_argument("--download_uvr5", action="store_true", help="Download UVR5 models")
    args = parser.parse_args()

    sources = {
        "HF": {
            "Pretrained": "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/pretrained_models.zip",
            "G2PW": "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip",
            "UVR5": "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/uvr5_weights.zip",
            "NLTK": "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/nltk_data.zip",
            "OpenJTalk": "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/open_jtalk_dic_utf_8-1.11.tar.gz"
        },
        "HF-Mirror": {
            "Pretrained": "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/pretrained_models.zip",
            "G2PW": "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip",
            "UVR5": "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/uvr5_weights.zip",
            "NLTK": "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/nltk_data.zip",
            "OpenJTalk": "https://hf-mirror.com/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/open_jtalk_dic_utf_8-1.11.tar.gz"
        },
        "ModelScope": {
            "Pretrained": "https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/pretrained_models.zip",
            "G2PW": "https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/G2PWModel.zip",
            "UVR5": "https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/uvr5_weights.zip",
            "NLTK": "https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/nltk_data.zip",
            "OpenJTalk": "https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/open_jtalk_dic_utf_8-1.11.tar.gz"
        }
    }

    urls = sources[args.source]
    
    # 1. Pretrained Models
    if not os.path.exists("GPT_SoVITS/pretrained_models/sv"):
        if download_file(urls["Pretrained"], "pretrained_models.zip"):
            unzip_file("pretrained_models.zip", "GPT_SoVITS")
    else:
        print("Pretrained models already exist. Skipping.")

    # 2. G2PW Model
    if not os.path.exists("GPT_SoVITS/text/G2PWModel"):
        if download_file(urls["G2PW"], "G2PWModel.zip"):
            unzip_file("G2PWModel.zip", "GPT_SoVITS/text")
    else:
        print("G2PWModel already exists. Skipping.")

    # 3. UVR5 Models
    if args.download_uvr5:
        if not os.path.exists("tools/uvr5/uvr5_weights"):
            os.makedirs("tools/uvr5", exist_ok=True)
            if download_file(urls["UVR5"], "uvr5_weights.zip"):
                unzip_file("uvr5_weights.zip", "tools/uvr5")
        else:
             print("UVR5 models already exist. Skipping.")
             
    # 4. NLTK Data
    # For NLTK, we usually install to nltk_data in root or user directory. 
    # The original script installs to sys.prefix implementation which might be tricky across envs.
    # We will install to a local nltk_data folder in the root for portability if nltk looks there,
    # or rely on the user having it. But to match install.ps1 logic:
    
    nltk_path = os.path.join(sys.prefix, "nltk_data") # Attempt to match install.ps1 behavior roughly
    # Actually install.ps1 unzips to sys.prefix. Let's just unzip to root for now or handle gracefully.
    # "Invoke-Unzip 'nltk_data.zip' (python -c 'import sys; print(sys.prefix)').Trim()"
    
    print("Downloading NLTK Data...")
    if download_file(urls["NLTK"], "nltk_data.zip"):
         unzip_file("nltk_data.zip", sys.prefix) # Unzip directly to python env root similar to ps1

    # 5. OpenJTalk Dict
    print("Downloading Open JTalk Dict...")
    try:
        import pyopenjtalk
        target_path = os.path.dirname(pyopenjtalk.__file__)
        if download_file(urls["OpenJTalk"], "open_jtalk_dic_utf_8-1.11.tar.gz"):
             unzip_file("open_jtalk_dic_utf_8-1.11.tar.gz", target_path)
    except ImportError:
        print("pyopenjtalk not found. Skipping dictionary download.")

    print("Model download and setup completed.")

if __name__ == "__main__":
    main()
