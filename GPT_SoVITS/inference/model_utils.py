import os
import json
import torch
from GPT_SoVITS.module.models import SynthesizerTrn, SynthesizerTrnV3, Generator
from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from peft import LoraConfig, get_peft_model
from process_ckpt import get_sovits_version_from_path_fast, load_sovits_new
from config import name2sovits_path, name2gpt_path, pretrained_sovits_name
from sv import SV

v3v4set = {"v3", "v4"}

def clean_hifigan_model(models):
    if models.hifigan:
        models.hifigan = models.hifigan.cpu()
        models.hifigan = None
        torch.cuda.empty_cache()

def clean_bigvgan_model(models):
    if models.bigvgan:
        models.bigvgan = models.bigvgan.cpu()
        models.bigvgan = None
        torch.cuda.empty_cache()

def clean_sv_cn_model(models):
    if models.sv_cn:
        models.sv_cn.embedding_model = models.sv_cn.embedding_model.cpu()
        models.sv_cn = None
        torch.cuda.empty_cache()

def init_bigvgan(models, device, is_half):
    from BigVGAN import bigvgan
    now_dir = os.getcwd()
    models.bigvgan = bigvgan.BigVGAN.from_pretrained(
        "%s/GPT_SoVITS/pretrained_models/models--nvidia--bigvgan_v2_24khz_100band_256x" % (now_dir,),
        use_cuda_kernel=False,
    )
    models.bigvgan.remove_weight_norm()
    models.bigvgan = models.bigvgan.eval()
    clean_hifigan_model(models)
    clean_sv_cn_model(models)
    models.bigvgan = models.bigvgan.half().to(device) if is_half else models.bigvgan.to(device)

def init_hifigan(models, device, is_half):
    models.hifigan = Generator(
        initial_channel=100, resblock="1", resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        upsample_rates=[10, 6, 2, 2, 2], upsample_initial_channel=512,
        upsample_kernel_sizes=[20, 12, 4, 4, 4], gin_channels=0, is_bias=True,
    )
    models.hifigan.eval()
    models.hifigan.remove_weight_norm()
    now_dir = os.getcwd()
    v4_vocoder_path = os.environ.get("v4_vocoder_path", "%s/GPT_SoVITS/pretrained_models/gsv-v4-pretrained/vocoder.pth" % (now_dir,))
    state_dict_g = torch.load(v4_vocoder_path, map_location="cpu", weights_only=False)
    models.hifigan.load_state_dict(state_dict_g)
    clean_bigvgan_model(models)
    clean_sv_cn_model(models)
    models.hifigan = models.hifigan.half().to(device) if is_half else models.hifigan.to(device)

def init_sv_cn(models, device, is_half):
    models.sv_cn = SV(device, is_half)
    clean_bigvgan_model(models)
    clean_hifigan_model(models)

def change_sovits_weights(sovits_path, models, config_state, i18n, device, is_half, WEIGHTS_JSON_PATH, DictToAttrRecursive):
    if "！" in sovits_path or "!" in sovits_path:
        sovits_path = name2sovits_path[sovits_path]
    
    version, model_version, if_lora_v3 = get_sovits_version_from_path_fast(sovits_path)
    config_state.version = version
    config_state.model_version = model_version
    config_state.if_lora_v3 = if_lora_v3
    
    path_sovits_v3 = pretrained_sovits_name["v3"]
    path_sovits_v4 = pretrained_sovits_name["v4"]
    is_exist_s2gv3 = os.path.exists(path_sovits_v3)
    is_exist_s2gv4 = os.path.exists(path_sovits_v4)
    
    is_exist = is_exist_s2gv3 if model_version == "v3" else is_exist_s2gv4
    path_sovits = path_sovits_v3 if model_version == "v3" else path_sovits_v4
    
    if if_lora_v3 and not is_exist:
        info = f"{path_sovits} SoVITS {model_version} " + i18n("기본 모델이 없어 해당 LoRA 가중치를 로드할 수 없습니다.")
        print(info)
        raise FileExistsError(info)

    dict_s2 = load_sovits_new(sovits_path)
    hps = dict_s2["config"]
    hps = DictToAttrRecursive(hps)
    hps.model.semantic_frame_rate = "25hz"
    
    if "enc_p.text_embedding.weight" not in dict_s2["weight"]:
        hps.model.version = "v2"
    elif dict_s2["weight"]["enc_p.text_embedding.weight"].shape[0] == 322:
        hps.model.version = "v1"
    else:
        hps.model.version = "v2"
    
    config_state.version = hps.model.version
    
    if model_version not in v3v4set:
        if "Pro" not in model_version:
            model_version = config_state.version
        else:
            hps.model.version = model_version
        models.vq = SynthesizerTrn(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **hps.model,
        )
    else:
        hps.model.version = model_version
        models.vq = SynthesizerTrnV3(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=hps.data.n_speakers,
            **hps.model,
        )
        
    if "pretrained" not in sovits_path:
        try: del models.vq.enc_q
        except: pass
            
    models.vq = models.vq.half().to(device) if is_half else models.vq.to(device)
    models.vq.eval()
    
    if not if_lora_v3:
        models.vq.load_state_dict(dict_s2["weight"], strict=False)
    else:
        path_sovits = path_sovits_v3 if model_version == "v3" else path_sovits_v4
        models.vq.load_state_dict(load_sovits_new(path_sovits)["weight"], strict=False)
        lora_rank = dict_s2["lora_rank"]
        lora_config = LoraConfig(
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
            r=lora_rank, lora_alpha=lora_rank, init_lora_weights=True,
        )
        models.vq.cfm = get_peft_model(models.vq.cfm, lora_config)
        models.vq.load_state_dict(dict_s2["weight"], strict=False)
        models.vq.cfm = models.vq.cfm.merge_and_unload()
        models.vq.eval()

    config_state.hps = hps
    try:
        with open(WEIGHTS_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["SoVITS"][config_state.version] = sovits_path
        with open(WEIGHTS_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
    except: pass

def change_gpt_weights(gpt_path, models, config_state, device, is_half, WEIGHTS_JSON_PATH):
    if "！" in gpt_path or "!" in gpt_path:
        gpt_path = name2gpt_path[gpt_path]
    
    dict_s1 = torch.load(gpt_path, map_location="cpu", weights_only=False)
    config = dict_s1["config"]
    models.t2s = Text2SemanticLightningModule(config, "****", is_train=False)
    models.t2s.load_state_dict(dict_s1["weight"])
    if is_half: models.t2s = models.t2s.half()
    models.t2s = models.t2s.to(device)
    models.t2s.eval()
    config_state.hz = 50
    config_state.max_sec = config["data"]["max_sec"]
    config_state.gpt_config = config
    try:
        with open(WEIGHTS_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["GPT"][config_state.version] = gpt_path
        with open(WEIGHTS_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
    except: pass
