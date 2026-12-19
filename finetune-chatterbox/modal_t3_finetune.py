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
    .add_local_python_source("model_card")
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
def train_t3_modal():
    from train_model import train_model
    from schema import CustomTrainingArguments, ModelArguments, DataArguments, HubPushResult
    from hf_hub_utils import push_finetuned_model

    FINETUNED_MODEL_DIR = "{}/chatterbox".format(STORAGE_MOUNT)
    OUTPUT_DIR = "{}/output".format(STORAGE_MOUNT)
    RESUME_FROM_CHECKPOINT = None
    PRE_TRAINED_MODEL_DOWNLOAD_DIR = "{}/pre_trained_model_download".format(STORAGE_MOUNT)
    CACHE_DIR = "{}/cache".format(CACHE_MOUNT)

    MODEL_NAME = "ResembleAI/chatterbox"
    LOCAL_MODEL_DIR = None
    DATASET_NAME: str = "lyle-mlengineer/kenyan-celebs"

    PER_DEVICE_TRAIN_BATCH_SIZE = 1
    PER_DEVICE_EVAL_BATCH_SIZE = 1
    NUM_TRAIN_EPOCHS = 1
    LEARNING_RATE = 5e-4

    LANGUAGE_CODE: str = "sw"
    LANGUAGE_NAME: str = "Swahili"
    MAX_TEXT_LEN: int = 256
    MAX_SPEECH_LEN: int = 800
    AUDIO_PROMPT_DURATION: float = 5.0
    PUSH_TO_HUB: bool = True

    training_arguments = CustomTrainingArguments(
        output_dir=OUTPUT_DIR,
        finetuned_model_dir=FINETUNED_MODEL_DIR,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        resume_from_checkpoint=RESUME_FROM_CHECKPOINT,
        pre_trained_model_download_dir=PRE_TRAINED_MODEL_DOWNLOAD_DIR,
        cache_dir=CACHE_DIR,
        learning_rate=LEARNING_RATE,
        push_to_hub=False,
    )

    model_arguments = ModelArguments(
        model_name_or_path=MODEL_NAME,
        local_model_dir=LOCAL_MODEL_DIR,
        cache_dir=CACHE_DIR,
    )

    data_arguments = DataArguments(
        language=LANGUAGE_CODE,
        dataset_name=DATASET_NAME,
        max_speech_len=MAX_SPEECH_LEN,
        max_text_len=MAX_TEXT_LEN,
        audio_prompt_duration=AUDIO_PROMPT_DURATION,
    )

    # push_result = train_model(
    #     training_arguments=training_arguments,
    #     model_arguments=model_arguments,
    #     data_arguments=data_arguments,
    #     device="cpu",
    #     push_config=None,
    # )

    from hf_hub_utils import push_finetuned_model
    import os

    result = push_finetuned_model(
        checkpoint_dir=training_arguments.finetuned_model_dir,
        repo_id="lyle-mlengineer/chatterbox-sw",
        hf_token=os.environ["HF_TOKEN"],
        base_model="ResembleAI/chatterbox",
        languages=("sw",),
        language_name="Swahili",
        datasets=("lyle-mlengineer/kenyan-celebs",),
        license="apache-2.0",
        authors="Lyle M.",
        contact="lyle.m@outlook.com",
        model_name="Chatterbox Multilingual TTS - Swahili fine-tune",
        private=True,
    )

    print("Train function executed successfully!")

@app.local_entrypoint()
def main():
    print("Starting T3 finetuning...")
    train_t3_modal.remote()