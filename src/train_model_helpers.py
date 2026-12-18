from __future__ import annotations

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

#: File names of the frozen components in the base checkpoint repository.
BASE_COMPONENT_FILES: tuple[str, ...] = (
    "ve.pt",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "t3_mtl23ls_v2.safetensors",
)

#: Output name -> same-format file names that may provide it in the download directory.
#: Only identical formats are listed: a torch pickle must never be renamed to a
#: ``.safetensors`` file. Components with no matching source are rebuilt from the model.
COMPONENT_SOURCES: dict[str, tuple[str, ...]] = {
    "ve.safetensors": ("ve.safetensors",),
    "s3gen.safetensors": ("s3gen.safetensors",),
    "mtl_tokenizer.json": ("mtl_tokenizer.json",),
    "conds.pt": ("conds.pt",),
}


def download_huggingface_file(file_name: str, repo_id: str, download_dir: Path, cache_dir: Path) -> bool:
    """Download one file into ``download_dir``. Returns whether it succeeded."""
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
        return True
    except Exception as e:
        print(f"Could not download {file_name} from {repo_id}: {e}.")
        return False

def download_model(model_args: ModelArguments, training_args: CustomTrainingArguments, device: str) -> (ChatterboxMultilingualTTS, Path):
    print("Downloading model from Hugging Face Hub...")
    repo_to_download: str = model_args.model_name_or_path or REPO_ID
    print(f"Loading model from Hugging Face Hub: {repo_to_download}")
    download_dir = Path(training_args.output_dir) / training_args.pre_trained_model_download_dir
    print(f"Creating the download directory: {download_dir}")
    download_dir.mkdir(parents=True, exist_ok=True)
    print(f"Created the download directory: {download_dir}")
    files_to_download = list(BASE_COMPONENT_FILES)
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

def _save_safetensors(state_dict: dict, path: Path) -> None:
    """Write a state dict with safetensors, cloning tensors that share storage."""
    try:
        save_file(state_dict, path)
    except RuntimeError:
        # Shared or non-contiguous tensors are rejected by safetensors; detach and copy them.
        save_file({k: v.detach().cpu().clone().contiguous() for k, v in state_dict.items()}, path)


def _copy_component(source_dir: Path, output_dir: Path, name: str, candidates: tuple[str, ...]) -> Path | None:
    """Copy the first available source variant of ``name`` into ``output_dir``."""
    for candidate in candidates:
        source_path = source_dir / candidate
        if source_path.is_file():
            destination = output_dir / name
            shutil.copy2(source_path, destination)
            print(f"Copied {candidate} -> {name}")
            return destination
    return None


def materialize_frozen_components(
    chatterbox_model: ChatterboxMultilingualTTS | None,
    output_dir: Path,
    original_model_dir_for_copy: Path | None,
) -> list[str]:
    """Ensure the checkpoint directory holds every frozen component the model needs.

    Files are copied from the pretrained download directory when available and otherwise
    regenerated from the in-memory model, so the saved checkpoint is always a complete,
    loadable Chatterbox directory (ve, s3gen, tokenizer and default conditionals) rather
    than T3 weights alone.

    Returns:
        The component names that could not be produced.
    """
    missing: list[str] = []
    source_dir = Path(original_model_dir_for_copy) if original_model_dir_for_copy else None

    if source_dir is not None and not source_dir.is_dir():
        print(f"Warning: pretrained download directory {source_dir} does not exist; rebuilding components from memory.")
        source_dir = None

    for name, candidates in COMPONENT_SOURCES.items():
        if (output_dir / name).exists():
            continue

        if source_dir is not None:
            copied = _copy_component(source_dir, output_dir, name, candidates)
            if copied is not None:
                continue

        if chatterbox_model is None:
            missing.append(name)
            continue

        destination = output_dir / name
        try:
            if name == "ve.safetensors":
                _save_safetensors(chatterbox_model.ve.state_dict(), destination)
            elif name == "s3gen.safetensors":
                _save_safetensors(chatterbox_model.s3gen.state_dict(), destination)
            elif name == "mtl_tokenizer.json":
                chatterbox_model.tokenizer.tokenizer.save(str(destination))
            elif name == "conds.pt":
                if chatterbox_model.conds is None:
                    raise ValueError("the loaded model has no default conditionals")
                chatterbox_model.conds.save(destination)
            print(f"Regenerated {name} from the loaded model")
        except Exception as error:
            print(f"Could not rebuild {name} from the loaded model: {error}")
            missing.append(name)

    return missing


def save_trained_model(
    trainer: Trainer,
    training_args: CustomTrainingArguments,
    original_model_dir_for_copy: Path,
    chatterbox_model: ChatterboxMultilingualTTS | None = None,
) -> None:
    print("Saving trained model...")
    print("Saving finetuned T3 model weights for ChatterboxTTS...")
    trainer.save_model()
    t3_to_save = (
        trainer.model.t3
        if hasattr(trainer.model, "t3")
        else trainer.model.module.t3
    )
    finetuned_t3_state_dict = t3_to_save.state_dict()

    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_t3_safetensor_path = output_dir / "t3_mtl23ls_v2.safetensors"

    _save_safetensors(finetuned_t3_state_dict, output_t3_safetensor_path)
    print(f"Finetuned T3 model weights saved to {output_t3_safetensor_path}")

    missing_components = materialize_frozen_components(
        chatterbox_model, output_dir, original_model_dir_for_copy
    )
    if missing_components:
        print(
            "Warning: the checkpoint is missing frozen components "
            f"{missing_components}. The repository will not be a drop-in replacement for the base model."
        )
    else:
        print(f"Full model components structured in {output_dir}")


def run_training_loop(
    trainer: Trainer,
    training_args: CustomTrainingArguments, 
    original_model_dir_for_copy: Path,
    chatterbox_model: ChatterboxMultilingualTTS | None = None,
) -> None:
    print("Running training loop...")
    if training_args.do_train:
        print("Starting training loop...")
        train_result = trainer.train(
            resume_from_checkpoint=training_args.resume_from_checkpoint
        )
        save_trained_model(trainer, training_args, original_model_dir_for_copy, chatterbox_model)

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