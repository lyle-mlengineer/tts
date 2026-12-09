from src.schemas import ModelArguments, CustomTrainingArguments
from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS
from pathlib import Path
from src.chatterbox.tts import REPO_ID
from huggingface_hub import hf_hub_download
from transformers import EarlyStoppingCallback, Trainer
from src.speech_dataset import SpeechDataCollator, SpeechFineTuningDataset
from safetensors.torch import save_file
import shutil


def load_local_model(local_model_dir: str, device: str) -> ChatterboxMultilingualTTS:
    print(f"Loading model from local directory: {local_model_dir}")
    chatterbox_model = ChatterboxMultilingualTTS.from_checkpoint(local_model_dir, device)
    print("Local model loaded successfully.")

    return chatterbox_model

def download_huggingface_file(file_name: str, repo_id: str, download_dir: Path, cache_dir: Path):
    print(f"Downloading {file_name} from Hugging Face Hub from {repo_id}...")
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename=file_name,
            local_dir=download_dir,
            local_dir_use_symlinks=False,
            cache_dir=cache_dir,
        )
        print(f"Downloaded {file_name} from Hugging Face Hub from {repo_id} to {download_dir}.")
    except Exception as e:
        print(f"Could not download {file_name} from {repo_id}: {e}.")

def download_model(model_args: ModelArguments, training_args: CustomTrainingArguments, device: str) -> (ChatterboxMultilingualTTS, Path):
    print("Downloading model from Hugging Face Hub...")
    repo_to_download: str = model_args.model_name_or_path or REPO_ID
    print(f"Loading model from Hugging Face Hub: {repo_to_download}")
    download_dir = Path(training_args.output_dir) / training_args.pre_trained_model_download_dir
    print(f"Creating the download directory: {download_dir}")
    download_dir.mkdir(parents=True, exist_ok=True)
    print(f"Created the download directory: {download_dir}")
    files_to_download = [
        "ve.safetensors",
        "t3_mtl23ls_v2.safetensors",
        "s3gen.safetensors",
        "mtl_tokenizer.json",
        "conds.pt",
    ]
    print(f"Downloading the following files: {files_to_download}")
    for f in files_to_download:
        download_huggingface_file(f, repo_to_download, download_dir, training_args.cache_dir)

    print("Model downloaded successfully.")
    chatterbox_model = ChatterboxMultilingualTTS.from_pretrained(device)
    return chatterbox_model

def load_model(model_args: ModelArguments, training_args: CustomTrainingArguments, device: str) -> (ChatterboxMultilingualTTS, Path):
    original_model_dir_for_copy: str = None

    if model_args.local_model_dir:
        chatterbox_model = load_local_model(str(model_args.local_model_dir) + "/", device)
        original_model_dir_for_copy = model_args.local_model_dir
    else:
        chatterbox_model = download_model(model_args, training_args, device)
        # original_model_dir_for_copy = Path(training_args.output_dir) / training_args.pre_trained_model_download_dir
        original_model_dir_for_copy = f"{training_args.output_dir}/{training_args.pre_trained_model_download_dir}"

    return chatterbox_model, original_model_dir_for_copy

def create_callbacks(training_args: CustomTrainingArguments) -> list:
    print("Creating callbacks...")
    callbacks = []
    if (
        training_args.early_stopping_patience is not None
        and training_args.early_stopping_patience > 0
    ):
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=training_args.early_stopping_patience
            )
        )
        print("EarlyStoppingCallback created successfully.")
    return callbacks

def create_model_trainer(chatterbox_model: ChatterboxMultilingualTTS, train_dataset: SpeechFineTuningDataset, eval_dataset: SpeechFineTuningDataset, training_args: CustomTrainingArguments, data_collator: SpeechDataCollator, callbacks: list) -> Trainer:
    print("Creating model trainer...")
    trainer = Trainer(
        model=chatterbox_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks if callbacks else None,
    )
    if training_args.label_names is None:
        trainer.label_names = ["lables"]
    print("Model trainer created successfully.")
    return trainer

def save_trained_model(trainer: Trainer, training_args: CustomTrainingArguments, original_model_dir_for_copy: Path) -> None:
    print("Saving trained model...")
    print("Saving finetuned T3 model weights for ChatterboxTTS...")
    trainer.save_model()
    t3_to_save = (
        trainer.model.t3
        if hasattr(trainer.model, "t3")
        else trainer.model.module.t3
    )
    finetuned_t3_state_dict = t3_to_save.state_dict()

    output_t3_safetensor_path = (
        Path(training_args.output_dir) / "t3_mtl23ls_v2.safetensors"
    )
    
    save_file(finetuned_t3_state_dict, output_t3_safetensor_path)
    print(f"Finetuned T3 model weights saved to {output_t3_safetensor_path}")

    if original_model_dir_for_copy:
        for f_name in ["ve.safetensors", "s3gen.safetensors", "mtl_tokenizer.json"]:
            src_path = original_model_dir_for_copy / f_name
            if src_path.exists():
                shutil.copy2(src_path, Path(training_args.output_dir) / f_name)
        if (original_model_dir_for_copy / "conds.pt").exists():
            shutil.copy2(
                original_model_dir_for_copy / "conds.pt",
                Path(training_args.output_dir) / "conds.pt",
            )
        print(
            f"Full model components structured in {training_args.output_dir}"
        )

def run_training_loop(trainer: Trainer, training_args: CustomTrainingArguments, original_model_dir_for_copy: Path) -> None:
    print("Running training loop...")
    if training_args.do_train:
        print("Starting training loop...")
        train_result = trainer.train(
            resume_from_checkpoint=training_args.resume_from_checkpoint
        )
        save_trained_model(trainer, training_args, original_model_dir_for_copy)

        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

        print("Training loop completed successfully.")
    else:
        print("Skipping training loop.")

def run_eval_loop(trainer: Trainer, training_args: CustomTrainingArguments) -> dict:
    print("Running evaluation loop...")
    if training_args.do_eval:
        print("Starting evaluation loop...")
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)
        print("Evaluation loop completed successfully.")
        return metrics
    print("Skipping evaluation loop.")
    return {}