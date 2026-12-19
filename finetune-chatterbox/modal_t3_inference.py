from __future__ import annotations

import os
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

APP_NAME = os.environ.get("SAUTI_APP_NAME", "sauti-finetune")

STORAGE_MOUNT = "/storage"
CACHE_MOUNT = "/cache"
CHATTERBOX_DIR = f"{CACHE_MOUNT}/chatterbox-finetune"
HF_HOME = f"{CACHE_MOUNT}/huggingface"
TORCH_HOME = f"{CACHE_MOUNT}/torch"

DEVICE = os.environ.get("SAUTI_DEVICE", "cpu")
TTS_CPU = float(os.environ.get("SAUTI_CPU_CORES", "8"))
TTS_MEMORY = int(os.environ.get("SAUTI_MEMORY_MB", "16384"))
TORCH_THREADS = int(os.environ.get("SAUTI_TORCH_THREADS", "0"))  # 0 = let torch decide

TTS_TIMEOUT = int(os.environ.get("SAUTI_TTS_TIMEOUT", "3600"))
TTS_SCALEDOWN = int(os.environ.get("SAUTI_TTS_SCALEDOWN", "180"))
TTS_MIN_CONTAINERS = int(os.environ.get("SAUTI_MIN_CONTAINERS", "0"))
TTS_MAX_CONTAINERS = int(os.environ.get("SAUTI_TTS_MAX_CONTAINERS", "0"))  # 0 = unlimited
WEB_MAX_CONTAINERS = int(os.environ.get("SAUTI_WEB_MAX_CONTAINERS", "4"))

app = modal.App(APP_NAME)

storage_vol = modal.Volume.from_name("sauti-storage", create_if_missing=True)
cache_vol = modal.Volume.from_name("sauti-cache", create_if_missing=True)

BASE_ENV = {
    "HF_HOME": HF_HOME,
    "TORCH_HOME": TORCH_HOME,
}

base_image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("ffmpeg", "libsndfile1", "git", "curl", "libgomp1")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("chatterbox-tts", extra_options="--no-deps")
    .env(BASE_ENV)
    .add_local_python_source("chatterbox")
    .add_local_python_source("finetune_t3")
    .add_local_python_source("hf_hub_utils")
    .add_local_python_source("model_wrapper")
    .add_local_python_source("schema")
    .add_local_python_source("speech_dataset")
    .add_local_python_source("train_model_utils")
    .add_local_python_source("train_model")
    .add_local_dir(local_path="prompt_wavs", remote_path="/prompt_wavs")
)

@app.function(
    image=base_image,
    cpu=TTS_CPU,
    memory=TTS_MEMORY,
    volumes={CACHE_MOUNT: cache_vol, STORAGE_MOUNT: storage_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=TTS_TIMEOUT,
    scaledown_window=TTS_SCALEDOWN,
    min_containers=TTS_MIN_CONTAINERS,
    max_containers=TTS_MAX_CONTAINERS or None,
)
def inference_t3_modal(text: str, speaker: str = "abel"):
    from pathlib import Path
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    FINETUNED_MODEL_DIR = Path(f"{STORAGE_MOUNT}/chatterbox")
    print(f"Loading model from: {FINETUNED_MODEL_DIR}")
    model = ChatterboxMultilingualTTS.from_local(str(FINETUNED_MODEL_DIR), device="cpu")
    print("Model loaded successfully")

    speaker_wav = Path(f"/prompt_wavs/{speaker}.wav")
    if not speaker_wav.exists():
        speaker_wav = None

    wav = model.generate(
        text=text,
        language_id="sw",
        audio_prompt_path=str(speaker_wav) if speaker_wav else None,
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
        repetition_penalty=2.0,
        min_p=0.05,
        top_p=0.95,
    )
    print(f"Generated audio: {wav}")

    return wav

@app.local_entrypoint()
def main():
    import soundfile as sf
    from pathlib import Path

    text = "Habari yako, unakaribia kujifunza lugha ya Kiswahili kwa kutumia Chatterbox!"
    speaker = "abel"

    result = inference_t3_modal.remote(text, speaker)
    print(f"Result: {result}")

    import torch
    audio = result.detach().cpu().numpy() if torch.is_tensor(result) else result
    audio = audio.squeeze()

    file_path: Path = Path("temp") / f"{speaker}.wav"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(file_path, audio, 24000)
    print(f"Saved audio to: {file_path}")

    