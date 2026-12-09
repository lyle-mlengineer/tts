from dataclasses import dataclass
from pathlib import Path

AUDIO_VOLUME_NAME = "audio"
CACHE_DIR = "/cache"
OUTPUT_DIR = "/output"
AUDIO_DIR = "/audio"
MODEL_DIR: str = "chatterbox"
PRE_TRAINED_MODEL_DOWNLOAD_DIR: str = "pretrained"

DEVICE: str = "cuda"

DATASET_NAME: str = "lyle-mlengineer/kenyan-celebs"
MODEL_NAME: str = "ResembleAI/chatterbox" 
MODEL_OUTPUT_NAME: str = "chatterbox-finetune"

LANGUAGE_CODE: str = "sw"
MAX_TEXT_LEN: int = 256
MAX_SPEECH_LEN: int = 800
AUDIO_PROMPT_DURATION: float = 5.0


def train():
    from src.train_model import train_model
    from src.schemas import CustomTrainingArguments, ModelArguments, DataArguments

    training_arguments = CustomTrainingArguments(
        output_dir=f"{OUTPUT_DIR}/{MODEL_DIR}",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=1,
        # resume_from_checkpoint=f"{OUTPUT_DIR}/{MODEL_DIR}",
        resume_from_checkpoint=None,
        pre_trained_model_download_dir=f"{OUTPUT_DIR}/{PRE_TRAINED_MODEL_DOWNLOAD_DIR}",
        cache_dir=CACHE_DIR,
        learning_rate=5e-4,
    )

    model_arguments = ModelArguments(
        model_name_or_path=MODEL_NAME,
        local_model_dir=None,
        cache_dir=Path(CACHE_DIR),
    )

    data_arguments = DataArguments(
        language=LANGUAGE_CODE,
        dataset_name=DATASET_NAME,
        max_speech_len=MAX_SPEECH_LEN,
        max_text_len=MAX_TEXT_LEN,
        audio_prompt_duration=AUDIO_PROMPT_DURATION,
    )

    train_model(training_arguments=training_arguments, model_arguments=model_arguments, data_arguments=data_arguments, device="cpu")

if __name__ == "__main__":
    train()