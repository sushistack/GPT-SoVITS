import torch
import torchaudio
from module.mel_processing import mel_spectrogram_torch

def resample(audio_tensor, sr0, sr1, device, resample_transform_dict):
    key = "%s-%s-%s" % (sr0, sr1, str(device))
    if key not in resample_transform_dict:
        resample_transform_dict[key] = torchaudio.transforms.Resample(sr0, sr1).to(device)
    return resample_transform_dict[key](audio_tensor)

def get_spec(hps, filename, dtype, device, spectrogram_torch, is_v2pro=False, resample_func=None):
    """오디오에서 스펙트로그램 추출"""
    sr1 = int(hps.data.sampling_rate)
    import soundfile as sf
    audio_np, sr0 = sf.read(filename)
    if len(audio_np.shape) == 1:
        audio = torch.from_numpy(audio_np).float().unsqueeze(0)
    else:
        audio = torch.from_numpy(audio_np).float().transpose(0, 1)
    
    if sr0 != sr1:
        audio = audio.to(device)
        if audio.shape[0] == 2:
            audio = audio.mean(0).unsqueeze(0)
        if resample_func:
            audio = resample_func(audio, sr0, sr1, device)
    else:
        audio = audio.to(device)
        if audio.shape[0] == 2:
            audio = audio.mean(0).unsqueeze(0)

    maxx = audio.abs().max()
    if maxx > 1:
        audio /= min(2, maxx)
        
    spec = spectrogram_torch(
        audio,
        hps.data.filter_length,
        hps.data.sampling_rate,
        hps.data.hop_length,
        hps.data.win_length,
        center=False,
    )
    spec = spec.to(dtype)
    
    if is_v2pro and resample_func:
        audio = resample_func(audio, sr1, 16000, device).to(dtype)
    return spec, audio

spec_min = -12
spec_max = 2

def norm_spec(x):
    return (x - spec_min) / (spec_max - spec_min) * 2 - 1

def denorm_spec(x):
    return (x + 1) / 2 * (spec_max - spec_min) + spec_min


def merge_short_text_in_array(texts, threshold):
    if (len(texts)) < 2:
        return texts
    result = []
    text = ""
    for ele in texts:
        text += ele
        if len(text) >= threshold:
            result.append(text)
            text = ""
    if len(text) > 0:
        if len(result) == 0:
            result.append(text)
        else:
            result[len(result) - 1] += text
    return result

mel_fn = lambda x: mel_spectrogram_torch(
    x,
    **{
        "n_fft": 1024, "win_size": 1024, "hop_size": 256,
        "num_mels": 100, "sampling_rate": 24000, "fmin": 0,
        "fmax": None, "center": False,
    },
)

mel_fn_v4 = lambda x: mel_spectrogram_torch(
    x,
    **{
        "n_fft": 1280, "win_size": 1280, "hop_size": 320,
        "num_mels": 100, "sampling_rate": 32000, "fmin": 0,
        "fmax": None, "center": False,
    },
)

def audio_sr(audio, sr, device, models, i18n, DictToAttrRecursive):
    if models.sr == None:
        from tools.audio_sr import AP_BWE
        try:
            models.sr = AP_BWE(device, DictToAttrRecursive)
        except FileNotFoundError:
            print(i18n("초분해(SR) 모델의 파라미터를 다운로드하지 않았으므로 초분해를 수행하지 않습니다."))
            return audio.cpu().detach().numpy(), sr
    return models.sr(audio, sr)
