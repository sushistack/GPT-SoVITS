import os
import sys
import torch
import re

# Minimal Config for GPT-SoVITS CLI Environment

# Device Configuration
def get_device_dtype_sm(idx: int) -> tuple[torch.device, torch.dtype, float, float]:
    cpu = torch.device("cpu")
    if not torch.cuda.is_available():
        return cpu, torch.float32, 0.0, 0.0
    
    device_idx = idx
    try:
        cuda = torch.device(f"cuda:{idx}")
        capability = torch.cuda.get_device_capability(device_idx)
        name = torch.cuda.get_device_name(device_idx)
        mem_bytes = torch.cuda.get_device_properties(device_idx).total_memory
        mem_gb = mem_bytes / (1024**3) + 0.4
        major, minor = capability
        sm_version = major + minor / 10.0
        
        is_16_series = bool(re.search(r"16\d{2}", name)) and sm_version == 7.5
        
        if mem_gb < 4 or sm_version < 5.3:
            return cpu, torch.float32, 0.0, 0.0
        if sm_version == 6.1 or is_16_series == True:
            return cuda, torch.float32, sm_version, mem_gb
        if sm_version > 6.1:
            return cuda, torch.float16, sm_version, mem_gb
    except Exception:
        pass
        
    return cpu, torch.float32, 0.0, 0.0

IS_GPU = True
GPU_INFOS: list[str] = []
GPU_INDEX: set[int] = set()
GPU_COUNT = torch.cuda.device_count()
CPU_INFO: str = "0\tCPU"
tmp: list[tuple[torch.device, torch.dtype, float, float]] = []
memset: set[float] = set()

for i in range(max(GPU_COUNT, 1)):
    tmp.append(get_device_dtype_sm(i))

for j in tmp:
    device = j[0]
    memset.add(j[3])
    if device.type != "cpu":
        try:
            GPU_INFOS.append(f"{device.index}\t{torch.cuda.get_device_name(device.index)}")
            GPU_INDEX.add(device.index)
        except:
             pass

if not GPU_INFOS:
    IS_GPU = False
    GPU_INFOS.append(CPU_INFO)
    GPU_INDEX.add(0)

infer_device = max(tmp, key=lambda x: (x[2], x[3]))[0]
is_half = any(dtype == torch.float16 for _, dtype, _, _ in tmp)

# Weight Management
name2sovits_path = {}
name2gpt_path = {}

pretrained_sovits_name = {
    "v1": "GPT_SoVITS/pretrained_models/s2G488k.pth",
    "v2": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
    "v3": "GPT_SoVITS/pretrained_models/s2Gv3.pth",
    "v4": "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth",
    "v2Pro": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth",
    "v2ProPlus": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
}

pretrained_gpt_name = {
    "v1": "GPT_SoVITS/pretrained_models/s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt",
    "v2": "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
    "v3": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
    "v4": "GPT_SoVITS/pretrained_models/s1v3.ckpt",
}

def get_weights_names():
    SoVITS_names = [pretrained_sovits_name["v1"]]
    GPT_names = [pretrained_gpt_name["v1"]]
    
    # Try to scan directories if they exist (standard GSV structure)
    for folder in ["SoVITS_weights", "GPT_SoVITS/SoVITS_weights"]:
        if os.path.exists(folder):
            SoVITS_names += [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".pth")]
    for folder in ["GPT_weights", "GPT_SoVITS/GPT_weights"]:
        if os.path.exists(folder):
            GPT_names += [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".ckpt")]
            
    return SoVITS_names, GPT_names

# Env/Path Configuration
python_exec = sys.executable or "python"
exp_root = "logs"

class Config:
    def __init__(self):
        self.sovits_path = ""
        self.gpt_path = ""
        self.is_half = is_half
        
        self.cnhubert_path = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
        self.bert_path = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
        self.pretrained_sovits_path = "GPT_SoVITS/pretrained_models/s2G488k.pth"
        self.pretrained_gpt_path = "GPT_SoVITS/pretrained_models/s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt"
        
        self.exp_root = exp_root
        self.python_exec = python_exec
        self.infer_device = infer_device
