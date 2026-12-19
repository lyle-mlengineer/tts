def train_t3_modal():
    from train_model import train_model
    from schema import CustomTrainingArguments, ModelArguments, DataArguments
    import torch 
    from pathlib import Path

    STORAGE_MOUNT = "chatterbox-out"
    CACHE_MOUNT = "chatterbox-cache"

    FINETUNED_MODEL_DIR = "{}/chatterbox".format(STORAGE_MOUNT)
    OUTPUT_DIR = "{}/output".format(STORAGE_MOUNT)
    RESUME_FROM_CHECKPOINT = None
    checkpoints = [p for p in Path(OUTPUT_DIR).glob("checkpoint-*") if p.is_dir()]
    # if checkpoints:
    #     RESUME_FROM_CHECKPOINT = "{}/output".format(STORAGE_MOUNT)
    PRE_TRAINED_MODEL_DOWNLOAD_DIR = "{}/pre_trained_model_download".format(STORAGE_MOUNT)
    CACHE_DIR = "{}/cache".format(CACHE_MOUNT)

    MODEL_NAME = "ResembleAI/chatterbox"
    LOCAL_MODEL_DIR = None
    DATASET_NAME = [
        "lyle-mlengineer/kenyan-celebs",
        "lyle-mlengineer/whisper-finetune-dataset",
        "lyle-mlengineer/instagram-mixed-voices-dataset",
        "lyle-mlengineer/churchill-show-recordings-dataset",
    ]

    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    PER_DEVICE_TRAIN_BATCH_SIZE = 1
    PER_DEVICE_EVAL_BATCH_SIZE = 1
    NUM_TRAIN_EPOCHS = 1
    LEARNING_RATE = 5e-4

    LANGUAGE_CODE: str = "sw"
    LANGUAGE_NAME: str = "Swahili"
    MAX_TEXT_LEN: int = 256
    MAX_SPEECH_LEN: int = 800
    AUDIO_PROMPT_DURATION: float = 5.0
    PUSH_TO_HUB: bool = False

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
        push_to_hub=PUSH_TO_HUB,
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

    push_result = train_model(
        training_arguments=training_arguments,
        model_arguments=model_arguments,
        data_arguments=data_arguments,
        device="cpu",
        push_to_hub=False,
    )

    print("Train function executed successfully!")

train_t3_modal()