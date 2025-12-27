import os
import sys
import torch
import torchaudio
import librosa
import numpy as np
import json
from transformers import AutoModelForMaskedLM, AutoTokenizer

from GPT_SoVITS.inference.tts_utils import set_high_priority, set_seed, DictToAttrRecursive, Models, ConfigState
from GPT_SoVITS.inference.text_utils import splits, get_first, split, cut1, cut2, cut3, cut4, cut5, process_text
from GPT_SoVITS.inference.audio_utils import (
    resample as audio_resample, get_spec as audio_get_spec, norm_spec, denorm_spec, 
    merge_short_text_in_array, mel_fn, mel_fn_v4, audio_sr
)
from GPT_SoVITS.inference.model_utils import (
    change_sovits_weights as model_change_sovits_weights, 
    change_gpt_weights as model_change_gpt_weights,
    init_bigvgan, init_hifigan, init_sv_cn, clean_bigvgan_model, clean_hifigan_model, clean_sv_cn_model
)
from GPT_SoVITS.inference.feature_utils import (
    get_bert_feature, clean_text_inf, get_bert_inf, get_phones_and_bert as feature_get_phones_and_bert
)

from feature_extractor import cnhubert
from tools.i18n.i18n import I18nAuto, scan_language_list
from config import get_weights_names, name2sovits_path, name2gpt_path, pretrained_sovits_name
from module.mel_processing import mel_spectrogram_torch, spectrogram_torch

v3v4set = {"v3", "v4"}

class TTSPipeline:
    def __init__(self, device="cpu", is_half=False):
        self.device = device
        self.is_half = is_half
        self.models = Models()
        self.config = ConfigState()
        self.resample_transform_dict = {}
        self.punctuation = set(["!", "?", "…", ",", ".", "-", " "])
        self.WEIGHTS_JSON_PATH = "./weight.json"
        
        language = os.environ.get("language", "Auto")
        self.i18n = I18nAuto(language=language)
        
        self._init_context()
        self._load_initial_weights()
        self._init_vocoder()

    def _init_context(self):
        set_high_priority()
        bert_path = os.environ.get("bert_path", "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large")
        cnhubert_base_path = os.environ.get("cnhubert_base_path", "GPT_SoVITS/pretrained_models/chinese-hubert-base")
        
        self.models.tokenizer = AutoTokenizer.from_pretrained(bert_path)
        self.models.bert = AutoModelForMaskedLM.from_pretrained(bert_path).to(self.device)
        
        cnhubert.cnhubert_base_path = cnhubert_base_path
        self.models.ssl = cnhubert.get_model().to(self.device)
        
        if self.is_half:
            self.models.bert = self.models.bert.half()
            self.models.ssl = self.models.ssl.half()

    def _load_initial_weights(self):
        SoVITS_names, GPT_names = get_weights_names()
        self.config.version = os.environ.get("version", "v2")
        try:
            with open(self.WEIGHTS_JSON_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            sov_p = os.environ.get("sovits_path", data.get("SoVITS", {}).get(self.config.version, SoVITS_names[0]))
            gpt_p = os.environ.get("gpt_path", data.get("GPT", {}).get(self.config.version, GPT_names[-1]))
        except:
            sov_p = os.environ.get("sovits_path", SoVITS_names[0])
            gpt_p = os.environ.get("gpt_path", GPT_names[-1])
        
        self.change_sovits_weights(sov_p)
        self.change_gpt_weights(gpt_p)

    def _init_vocoder(self):
        if self.config.model_version == "v3": init_bigvgan(self.models, self.device, self.is_half)
        elif self.config.model_version == "v4": init_hifigan(self.models, self.device, self.is_half)
        elif self.config.model_version in {"v2Pro", "v2ProPlus"}: init_sv_cn(self.models, self.device, self.is_half)

    def change_sovits_weights(self, path):
        model_change_sovits_weights(path, self.models, self.config, self.i18n, self.device, self.is_half, self.WEIGHTS_JSON_PATH, DictToAttrRecursive)

    def change_gpt_weights(self, path):
        model_change_gpt_weights(path, self.models, self.config, self.device, self.is_half, self.WEIGHTS_JSON_PATH)

    def get_phones_and_bert(self, text, lang, ver, final=False):
        return feature_get_phones_and_bert(text, lang, ver, self.device, self.is_half, lambda t, w: get_bert_feature(t, w, self.models.tokenizer, self.models.bert, self.device), final)

    def get_tts_wav(self, ref_wav_path, prompt_text, prompt_language, text, text_language, how_to_cut=None, top_k=20, top_p=0.6, temperature=0.6, ref_free=False, speed=1, sample_steps=8, if_sr=False, pause_second=0.3):
        if how_to_cut is None: how_to_cut = self.i18n("자르지 않음")
        
        dict_language_v1 = {self.i18n("중국어"): "all_zh", self.i18n("영어"): "en", self.i18n("일본어"): "all_ja", self.i18n("중한 혼합"): "zh", self.i18n("일영 혼합"): "ja", self.i18n("다국어 혼합"): "auto"}
        dict_language_v2 = {self.i18n("중국어"): "all_zh", self.i18n("영어"): "en", self.i18n("일본어"): "all_ja", self.i18n("광둥어"): "all_yue", self.i18n("한국어"): "all_ko", self.i18n("중한 혼합"): "zh", self.i18n("일영 혼합"): "ja", self.i18n("광동어-영어 혼합"): "yue", self.i18n("한국어-영어 혼합"): "ko", self.i18n("다국어 혼합"): "auto", self.i18n("다국어 혼합(광둥어)"): "auto_yue"}
        
        dict_lang = dict_language_v1 if self.config.version == "v1" else dict_language_v2
        p_lang, t_lang = dict_lang[prompt_language], dict_lang[text_language]
        
        if not prompt_text: ref_free = True
        if self.config.model_version in v3v4set: ref_free = False
        if self.config.model_version not in {"v3", "v4", "v2Pro", "v2ProPlus"}:
            clean_bigvgan_model(self.models); clean_hifigan_model(self.models); clean_sv_cn_model(self.models)

        hps = self.config.hps
        dtype = torch.float16 if self.is_half else torch.float32
        
        # Text cutting
        if how_to_cut == self.i18n("4문장마다 자르기"): text = cut1(text, self.punctuation)
        elif how_to_cut == self.i18n("50자마다 자르기"): text = cut2(text, self.punctuation)
        elif how_to_cut == self.i18n("중국어 마침표(。) 기준 자르기"): text = cut3(text, self.punctuation)
        elif how_to_cut == self.i18n("영어 마침표(.) 기준 자르기"): text = cut4(text, self.punctuation)
        elif how_to_cut == self.i18n("문장 부호 기준 자르기"): text = cut5(text)
        
        texts = merge_short_text_in_array(process_text(text.split("\n"), self.i18n), 5)
        
        # Reference processing
        prompt = phones1 = bert1 = None
        if not ref_free:
            prompt_text = prompt_text.strip("\n")
            if prompt_text[-1] not in splits: prompt_text += "。" if p_lang != "en" else "."
            wav16k, _ = librosa.load(ref_wav_path, sr=16000)
            wav16k = torch.from_numpy(wav16k).to(self.device)
            if self.is_half: wav16k = wav16k.half()
            ssl_content = self.models.ssl.model(wav16k.unsqueeze(0))["last_hidden_state"].transpose(1, 2)
            prompt = self.models.vq.extract_latent(ssl_content)[0, 0].unsqueeze(0)
            phones1, bert1, _ = self.get_phones_and_bert(prompt_text, p_lang, self.config.version)

        audio_opt = []
        zero_wav = torch.zeros(int(hps.data.sampling_rate * pause_second), device=self.device, dtype=dtype)
        
        for i_text, text in enumerate(texts):
            if not text.strip(): continue
            if text[-1] not in splits: text += "。" if t_lang != "en" else "."
            phones2, bert2, _ = self.get_phones_and_bert(text, t_lang, self.config.version)
            
            bert = torch.cat([bert1, bert2], 1) if not ref_free else bert2
            p_ids = torch.LongTensor((phones1 if not ref_free else []) + phones2).to(self.device).unsqueeze(0)
            
            with torch.no_grad():
                pred_semantic, idx = self.models.t2s.model.infer_panel(
                    p_ids, torch.tensor([p_ids.shape[-1]], device=self.device), 
                    None if ref_free else prompt, bert.to(self.device).unsqueeze(0), 
                    top_k=top_k, top_p=top_p, temperature=temperature, early_stop_num=self.config.hz * self.config.max_sec
                )
                pred_semantic = pred_semantic[:, -idx:].unsqueeze(0)

            # Synthesis
            if self.config.model_version not in v3v4set:
                is_v2pro = self.config.model_version in {"v2Pro", "v2ProPlus"}
                if is_v2pro and self.models.sv_cn == None: init_sv_cn(self.models, self.device, self.is_half)
                refers, audio_tensor = audio_get_spec(hps, ref_wav_path, dtype, self.device, spectrogram_torch, is_v2pro, 
                                                     lambda a, s0, s1, d: audio_resample(a, s0, s1, d, self.resample_transform_dict))
                refers = [refers]
                sv_emb = [self.models.sv_cn.compute_embedding3(audio_tensor)] if is_v2pro else None
                audio = self.models.vq.decode(pred_semantic, torch.LongTensor(phones2).to(self.device).unsqueeze(0), refers, speed=speed, sv_emb=sv_emb)[0][0]
            else:
                refer, audio_tensor = audio_get_spec(hps, ref_wav_path, dtype, self.device, spectrogram_torch, False, 
                                                    lambda a, s0, s1, d: audio_resample(a, s0, s1, d, self.resample_transform_dict))
                fea_ref, ge = self.models.vq.decode_encp(prompt.unsqueeze(0), torch.LongTensor(phones1).to(self.device).unsqueeze(0), refer)
                import soundfile as sf
                audio_np, sr = sf.read(ref_wav_path)
                if len(audio_np.shape) == 1:
                    ref_audio = torch.from_numpy(audio_np).float().unsqueeze(0)
                else:
                    ref_audio = torch.from_numpy(audio_np).float().transpose(0, 1)
                ref_audio = ref_audio.to(self.device).float()
                if ref_audio.shape[0] == 2: ref_audio = ref_audio.mean(0).unsqueeze(0)
                
                tgt_sr = 24000 if self.config.model_version == "v3" else 32000
                if sr != tgt_sr: ref_audio = audio_resample(ref_audio, sr, tgt_sr, self.device, self.resample_transform_dict)
                
                mel2 = norm_spec(mel_fn(ref_audio) if self.config.model_version == "v3" else mel_fn_v4(ref_audio))
                T_min, Tref, Tchunk = min(mel2.shape[2], fea_ref.shape[2]), (468 if self.config.model_version == "v3" else 500), (934 if self.config.model_version == "v3" else 1000)
                if T_min > Tref: mel2, fea_ref, T_min = mel2[:, :, -Tref:], fea_ref[:, :, -Tref:], Tref
                
                fea_todo, ge = self.models.vq.decode_encp(pred_semantic, torch.LongTensor(phones2).to(self.device).unsqueeze(0), refer, ge, speed)
                cfm_resss = []
                idx, chunk_len = 0, Tchunk - T_min
                while True:
                    f_chunk = fea_todo[:, :, idx : idx + chunk_len]
                    if f_chunk.shape[-1] == 0: break
                    idx += chunk_len
                    fea = torch.cat([fea_ref, f_chunk], 2).transpose(2, 1)
                    res = self.models.vq.cfm.inference(fea, torch.LongTensor([fea.size(1)], device=fea.device), mel2.to(dtype), sample_steps, 0)
                    res = res[:, :, mel2.shape[2] :]
                    mel2, fea_ref = res[:, :, -T_min:], f_chunk[:, :, -T_min:]
                    cfm_resss.append(res)
                
                cfm_res = denorm_spec(torch.cat(cfm_resss, 2))
                vocoder = self.models.bigvgan if self.config.model_version == "v3" else self.models.hifigan
                if vocoder is None:
                    if self.config.model_version == "v3": init_bigvgan(self.models, self.device, self.is_half)
                    else: init_hifigan(self.models, self.device, self.is_half)
                    vocoder = self.models.bigvgan if self.config.model_version == "v3" else self.models.hifigan
                with torch.inference_mode(): audio = vocoder(cfm_res)[0][0]

            if torch.abs(audio).max() > 1: audio = audio / torch.abs(audio).max()
            audio_opt.append(audio); audio_opt.append(zero_wav)

        audio_opt = torch.cat(audio_opt, 0)
        opt_sr = 32000 if self.config.model_version in {"v1", "v2", "v2Pro", "v2ProPlus"} else (24000 if self.config.model_version == "v3" else 48000)
        if if_sr and opt_sr == 24000:
            audio_opt, opt_sr = audio_sr(audio_opt.unsqueeze(0), opt_sr, self.device, self.models, self.i18n, DictToAttrRecursive)
            if np.abs(audio_opt).max() > 1: audio_opt /= np.abs(audio_opt).max()
        else: audio_opt = audio_opt.cpu().detach().numpy()
        yield opt_sr, (audio_opt * 32767).astype(np.int16)
