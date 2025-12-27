import os
import random
import torch
import numpy as np
import psutil

def set_high_priority():
    """현재 Python 프로세스를 HIGH_PRIORITY_CLASS로 설정"""
    if os.name != "nt":
        return # Windows에서만 유효
    p = psutil.Process(os.getpid())
    try:
        p.nice(psutil.HIGH_PRIORITY_CLASS)
        print("프로세스 우선순위를 High로 설정했습니다.")
    except psutil.AccessDenied:
        print("권한이 부족하여 우선순위를 수정할 수 없습니다 (관리자 권한으로 실행하세요)")

def set_seed(seed):
    if seed == -1:
        seed = random.randint(0, 1000000)
    seed = int(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

class DictToAttrRecursive(dict):
    def __init__(self, input_dict):
        super().__init__(input_dict)
        for key, value in input_dict.items():
            if isinstance(value, dict):
                value = DictToAttrRecursive(value)
            self[key] = value
            setattr(self, key, value)

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(f"Attribute {item} not found")

    def __setattr__(self, key, value):
        if isinstance(value, dict):
            value = DictToAttrRecursive(value)
        super(DictToAttrRecursive, self).__setitem__(key, value)
        super().__setattr__(key, value)

    def __delattr__(self, item):
        try:
            del self[item]
        except KeyError:
            raise AttributeError(f"Attribute {item} not found")

class Models:
    def __init__(self):
        self.vq = None
        self.t2s = None
        self.hifigan = None
        self.bigvgan = None
        self.sv_cn = None
        self.sr = None
        self.ssl = None
        self.bert = None
        self.tokenizer = None

class ConfigState:
    def __init__(self):
        self.version = "v2"
        self.model_version = "v2"
        self.hps = None
        self.if_lora_v3 = False
        self.hz = 50
        self.max_sec = 135
        self.gpt_config = None
