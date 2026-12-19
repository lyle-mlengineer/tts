import numpy as np
import librosa
import os
from torch.utils.data import Dataset
from typing import Any
import datasets
from datasets import (
    Audio,
    Dataset as HFDataset,
    DatasetDict,
    Value,
    concatenate_datasets,
    load_dataset,
)
from datasets.download.download_config import DownloadConfig
from huggingface_hub import snapshot_download
from pathlib import Path
from chatterbox.tts import punc_norm
import torch.nn.functional as F
from schema import DataArguments, CustomTrainingArguments
from dataclasses import dataclass
from chatterbox.models.t3.modules.t3_config import T3Config
import torch


class SpeechFineTuningDataset(Dataset):
    def __init__(
        self,
        data_args: DataArguments,
        speech_tokenizer: Any,
        text_tokenizer: Any,
        voice_encoder: Any,
        s3_sr: int,
        t3_config: T3Config,
        hf_dataset: datasets.Dataset,
        device: str
    ):
        self.data_args = data_args
        self.speech_tokenizer = speech_tokenizer
        self.text_tokenizer = text_tokenizer
        self.voice_encoder = voice_encoder
        self.chatterbox_t3_config = t3_config
        self.hf_dataset = hf_dataset
        self.s3_sr = s3_sr

        self.enc_cond_audio_len_samples = int(
            data_args.audio_prompt_duration * self.s3_sr
        )

        self.device = device

    def __len__(self):
        return len(self.hf_dataset)

    def _load_audio_from_item(self, idx) -> np.ndarray:
        item = self.hf_dataset[idx]
        audio_data = item[self.data_args.audio_column_name]
        wav_array = audio_data["array"]
        original_sr = audio_data["sampling_rate"]

        if original_sr != self.s3_sr:
            wav_16k = librosa.resample(
                wav_array, orig_sr=original_sr, target_sr=self.s3_sr
            )
        else:
            wav_16k = wav_array.copy()

        if wav_16k.ndim > 1:
            wav_16k = librosa.to_mono(wav_16k)
        if wav_16k.dtype != np.float32:
            wav_16k = wav_16k.astype(np.float32)
        
        return wav_16k

    def _load_text_from_item(self, idx) -> str:
        item = self.hf_dataset[idx]
        text = item[self.data_args.text_column_name]
        return text

    def __getitem__(self, idx) -> dict[str, torch.Tensor | float]:
        wav_16k = self._load_audio_from_item(idx)
        text = self._load_text_from_item(idx)

        speaker_emb_np = self.voice_encoder.embeds_from_wavs(
            [wav_16k], sample_rate=self.s3_sr
        )
        speaker_emb = torch.from_numpy(speaker_emb_np[0])

        normalized_text = punc_norm(text)
        raw_text_tokens = self.text_tokenizer.text_to_tokens(
            normalized_text, language_id=self.data_args.language
        ).squeeze(0)
        text_tokens = F.pad(
            raw_text_tokens, (1, 0), value=self.chatterbox_t3_config.start_text_token
        )
        text_tokens = F.pad(
            text_tokens, (0, 1), value=self.chatterbox_t3_config.stop_text_token
        )
        if len(text_tokens) > self.data_args.max_text_len:
            text_tokens = text_tokens[: self.data_args.max_text_len - 1]
            text_tokens = torch.cat(
                [
                    text_tokens,
                    torch.tensor(
                        [self.chatterbox_t3_config.stop_text_token],
                        device=text_tokens.device,
                    ),
                ]
            )
        text_token_len = torch.tensor(len(text_tokens), dtype=torch.long)

        try:
            raw_speech_tokens_batch, speech_token_lengths_batch = (
                self.speech_tokenizer.forward([wav_16k])
            )
            if raw_speech_tokens_batch is None or speech_token_lengths_batch is None:
                print(f"S3Tokenizer returned None for item {idx}. Skipping.")
                return None
            raw_speech_tokens = raw_speech_tokens_batch.squeeze(0)[
                : speech_token_lengths_batch.squeeze(0).item()
            ]
        except Exception as e:
            print(f"Error getting speech tokens for item {idx}: {e}. Skipping.")
            return None

        speech_tokens = F.pad(
            raw_speech_tokens,
            (1, 0),
            value=self.chatterbox_t3_config.start_speech_token,
        )
        speech_tokens = F.pad(
            speech_tokens, (0, 1), value=self.chatterbox_t3_config.stop_speech_token
        )
        if len(speech_tokens) > self.data_args.max_speech_len:
            speech_tokens = speech_tokens[: self.data_args.max_speech_len - 1]
            speech_tokens = torch.cat(
                [
                    speech_tokens,
                    torch.tensor(
                        [self.chatterbox_t3_config.stop_speech_token],
                        device=speech_tokens.device,
                    ),
                ]
            )
        speech_token_len = torch.tensor(len(speech_tokens), dtype=torch.long)

        cond_audio_segment = wav_16k[: self.enc_cond_audio_len_samples]
        if len(cond_audio_segment) == 0:
            cond_prompt_speech_tokens = torch.zeros(
                self.chatterbox_t3_config.speech_cond_prompt_len, dtype=torch.long
            )
        else:
            try:
                cond_prompt_tokens_batch, _ = self.speech_tokenizer.forward(
                    [cond_audio_segment],
                    max_len=self.chatterbox_t3_config.speech_cond_prompt_len,
                )
                if cond_prompt_tokens_batch is None:
                    #  print(f"S3Tokenizer returned None for cond_prompt for item {idx}. Using zeros.")
                    cond_prompt_speech_tokens = torch.zeros(
                        self.chatterbox_t3_config.speech_cond_prompt_len,
                        dtype=torch.long,
                    )
                else:
                    cond_prompt_speech_tokens = cond_prompt_tokens_batch.squeeze(0)
            except Exception as e:
                # print(f"Error getting cond prompt tokens for item {idx}: {e}. Using zeros.")
                cond_prompt_speech_tokens = torch.zeros(
                    self.chatterbox_t3_config.speech_cond_prompt_len, dtype=torch.long
                )

        if (
            cond_prompt_speech_tokens.size(0)
            != self.chatterbox_t3_config.speech_cond_prompt_len
        ):
            current_len = cond_prompt_speech_tokens.size(0)
            target_len = self.chatterbox_t3_config.speech_cond_prompt_len
            if current_len > target_len:
                cond_prompt_speech_tokens = cond_prompt_speech_tokens[:target_len]
            else:
                cond_prompt_speech_tokens = F.pad(
                    cond_prompt_speech_tokens, (0, target_len - current_len), value=0
                )

        emotion_adv_scalar = 0.5
        emotion_adv_scalar_tensor = torch.tensor(emotion_adv_scalar, dtype=torch.float)

        return_dict = {
            "text_tokens": text_tokens.long().to(self.device),
            "text_token_lens": text_token_len.long().to(self.device),
            "speech_tokens": speech_tokens.long().to(self.device),
            "speech_token_lens": speech_token_len.long().to(self.device),
            "t3_cond_speaker_emb": speaker_emb.float().to(self.device),
            "t3_cond_prompt_speech_tokens": cond_prompt_speech_tokens.long().to(
                self.device
            ),
            "t3_cond_emotion_adv": emotion_adv_scalar_tensor.to(self.device),
        }

        return return_dict

@dataclass
class SpeechDataCollator:
    t3_config: T3Config  # Chatterbox T3Config
    text_pad_token_id: int
    speech_pad_token_id: int

    def __call__(self, features: list[str, Any]) -> dict[str, Any]:
        valid_features = [f for f in features if f is not None]

        if not valid_features:
            print(
                "SpeechDataCollator received no valid features. Returning empty batch."
            )
            return {}
        features = valid_features

        batch_size = len(features)
        text_tokens_list = [f["text_tokens"] for f in features]
        speech_tokens_list = [f["speech_tokens"] for f in features]
        max_text_len = max(len(t) for t in text_tokens_list)
        max_speech_len = max(len(t) for t in speech_tokens_list)

        # Pad text tokens
        padded_text_tokens = torch.stack(
            [
                F.pad(t, (0, max_text_len - len(t)), value=self.text_pad_token_id)
                for t in text_tokens_list
            ]
        )  # shape: (B, max_text_len)

        # Pad speech tokens
        padded_speech_tokens = torch.stack(
            [
                F.pad(s, (0, max_speech_len - len(s)), value=self.speech_pad_token_id)
                for s in speech_tokens_list
            ]
        )  # shape: (B, max_speech_len)

        # Collect lengths
        text_token_lens = torch.stack([f["text_token_lens"] for f in features])  # (B,)
        speech_token_lens = torch.stack(
            [f["speech_token_lens"] for f in features]
        )  # (B,)

        # Collect conditionals
        t3_cond_speaker_emb = torch.stack(
            [f["t3_cond_speaker_emb"] for f in features]
        )  # (B, D_speaker)
        t3_cond_prompt_speech_tokens = torch.stack(
            [f["t3_cond_prompt_speech_tokens"] for f in features]
        )  # (B, prompt_len)
        emotion_adv_scalars = torch.stack(
            [f["t3_cond_emotion_adv"] for f in features]
        )  # (B, 1, 1)
        t3_cond_emotion_adv = emotion_adv_scalars.view(batch_size, 1, 1)

        IGNORE_ID = -100
        prompt_len = self.t3_config.speech_cond_prompt_len

        # --- Build labels_text ---
        # Shift off BOS from padded_text_tokens: new length = max_text_len - 1
        shifted_text = padded_text_tokens[
            :, 1:
        ].contiguous()  # shape: (B, max_text_len - 1)
        T_text = shifted_text.size(1)

        # Mask positions t >= (text_len - 1)
        text_lens_minus_one = (text_token_lens - 1).clamp(min=0)  # (B,)
        arange_text = torch.arange(T_text, device=shifted_text.device)  # (T_text,)
        mask_pad_text = arange_text[None] >= text_lens_minus_one[:, None]  # (B, T_text)

        labels_text = shifted_text.clone()  # (B, T_text)
        labels_text[mask_pad_text] = IGNORE_ID  # set pad/beyond to -100

        # --- Build labels_speech ---
        # Shift off BOS from padded_speech_tokens: new length = max_speech_len - 1
        shifted_speech = padded_speech_tokens[
            :, 1:
        ].contiguous()  # shape: (B, max_speech_len - 1)
        T_speech = shifted_speech.size(1)

        # Mask positions t >= (speech_len - 1)
        speech_lens_minus_one = (speech_token_lens - 1).clamp(min=0)  # (B,)
        arange_speech = torch.arange(
            T_speech, device=shifted_speech.device
        )  # (T_speech,)
        mask_pad_speech = (
            arange_speech[None] >= speech_lens_minus_one[:, None]
        )  # (B, T_speech)

        # Mask positions t < prompt_len
        mask_prompt = (
            arange_speech[None] < prompt_len
        )  # (1, T_speech) -> broadcast to (B, T_speech)
        mask_prompt = mask_prompt.expand(batch_size, T_speech)

        # Combine masks
        mask_speech_total = mask_pad_speech | mask_prompt  # (B, T_speech)

        labels_speech = shifted_speech.clone()  # (B, T_speech)
        labels_speech[mask_speech_total] = IGNORE_ID  # set prompt & pad to -100

        return {
            "text_tokens": padded_text_tokens,
            "text_token_lens": text_token_lens,
            "speech_tokens": padded_speech_tokens,
            "speech_token_lens": speech_token_lens,
            "t3_cond_speaker_emb": t3_cond_speaker_emb,
            "t3_cond_prompt_speech_tokens": t3_cond_prompt_speech_tokens,
            "t3_cond_emotion_adv": t3_cond_emotion_adv,
            "labels_text": labels_text,  # (B, max_text_len - 1) masked with -100
            "labels_speech": labels_speech,  # (B, max_speech_len - 1) masked with -100
        }

def _dataset_names(data_args: DataArguments) -> list[str]:
    name = data_args.dataset_name
    if isinstance(name, str):
        return [name]
    return list(name)


def _pick_eval_split(raw: DatasetDict, data_args: DataArguments):
    if data_args.eval_split_name and data_args.eval_split_name in raw:
        return raw[data_args.eval_split_name]
    for candidate in ("validation", "test"):
        if candidate in raw:
            return raw[candidate]
    return None


TEXT_COLUMN_CANDIDATES = ("text", "transcript", "transcription", "sentence", "caption", "content")
AUDIO_COLUMN_CANDIDATES = ("audio", "wav", "speech", "audio_array")


def _resolve_column(split: HFDataset, configured: str, candidates: tuple[str, ...]) -> str:
    if configured in split.column_names:
        return configured
    for candidate in candidates:
        if candidate in split.column_names:
            return candidate
    raise ValueError(
        f"Could not find a text/audio column in {split.column_names}; "
        f"configured names: text={configured!r}"
    )


def _download_repo_audio(name: str, cache_dir: str, token: str | None) -> Path:
    """Download a dataset repo's audio/ folder so path-referenced audio can be decoded."""
    local_dir = Path(cache_dir) / "repo_audio" / name.replace("/", "__")
    if not (local_dir / ".done").exists():
        snapshot_download(
            repo_id=name,
            repo_type="dataset",
            allow_patterns=["audio/*"],
            local_dir=str(local_dir),
            token=token,
        )
        (local_dir / ".done").touch()
    return local_dir


def _rewrite_audio_paths(
    split: HFDataset, audio_col: str, repo_audio_dir: Path
) -> HFDataset:
    """Point path-only audio references at files downloaded from the dataset repo."""
    import pyarrow as pa

    table = split.data
    col_idx = split.column_names.index(audio_col)
    audio_chunked = table.column(audio_col).combine_chunks()

    def _resolve(p):
        if p and not Path(p).is_absolute():
            candidate = repo_audio_dir / p
            if candidate.exists():
                return str(candidate)
        return p

    if pa.types.is_string(audio_chunked.type) or pa.types.is_large_string(
        audio_chunked.type
    ):
        new_paths = [_resolve(p) for p in audio_chunked.to_pylist()]
        new_column = pa.array(new_paths, type=audio_chunked.type)
    else:
        struct_type = audio_chunked.type
        paths = audio_chunked.field("path").to_pylist()
        blobs = audio_chunked.field("bytes").to_pylist()
        new_paths = [_resolve(p) for p in paths]
        new_column = pa.StructArray.from_arrays(
            [
                pa.array(new_paths, type=struct_type.field("path").type),
                pa.array(blobs, type=struct_type.field("bytes").type),
            ],
            names=["path", "bytes"],
        )

    new_table = table.set_column(col_idx, audio_col, new_column)
    return HFDataset(
        new_table, info=datasets.DatasetInfo(features=split.features)
    )


def _prepare_split(
    split: HFDataset, data_args: DataArguments, repo_audio_dir: Path | None = None
) -> HFDataset:
    text_col = _resolve_column(split, data_args.text_column_name, TEXT_COLUMN_CANDIDATES)
    audio_col = _resolve_column(split, data_args.audio_column_name, AUDIO_COLUMN_CANDIDATES)

    if repo_audio_dir is not None and (repo_audio_dir / "audio").is_dir():
        split = _rewrite_audio_paths(split, audio_col, repo_audio_dir)

    split = split.cast_column(audio_col, Audio(sampling_rate=16000))

    keep = [c for c in (text_col, audio_col) if c in split.column_names]
    if len(keep) != len(split.column_names):
        split = split.select_columns(keep)

    if text_col != data_args.text_column_name:
        split = split.rename_column(text_col, data_args.text_column_name)
    if audio_col != data_args.audio_column_name:
        split = split.rename_column(audio_col, data_args.audio_column_name)

    split = split.cast_column(data_args.text_column_name, Value("string"))
    return split


def load_speech_dataset(data_args: DataArguments, train_args: CustomTrainingArguments) -> DatasetDict:
    print("Loading and processing datasets...")
    names = _dataset_names(data_args)
    hf_token = os.environ.get("HF_TOKEN")
    download_config = DownloadConfig(token=hf_token) if hf_token else None

    train_datasets: list[HFDataset] = []
    eval_datasets: list[HFDataset] = []

    for name in names:
        print(f"Loading dataset '{name}' from Hugging Face Hub.")
        raw = load_dataset(
            name,
            cache_dir=train_args.cache_dir,
            download_config=download_config,
        )
        print(f"Dataset '{name}' loaded successfully from Hugging Face Hub.")

        repo_audio_dir = _download_repo_audio(name, train_args.cache_dir, hf_token)

        train_datasets.append(
            _prepare_split(raw[data_args.train_split_name], data_args, repo_audio_dir)
        )
        eval_split = _pick_eval_split(raw, data_args)
        if eval_split is not None:
            eval_datasets.append(
                _prepare_split(eval_split, data_args, repo_audio_dir)
            )

    train_hf_dataset = concatenate_datasets(train_datasets)

    eval_hf_dataset = None
    if train_args.do_eval and eval_datasets:
        eval_hf_dataset = concatenate_datasets(eval_datasets)
    elif (
        train_args.do_eval
        and data_args.eval_split_size > 0
        and len(train_hf_dataset) > 1
    ):
        print(
            f"Splitting train dataset for evaluation with ratio {data_args.eval_split_size}"
        )
        split_dataset = train_hf_dataset.train_test_split(
            test_size=data_args.eval_split_size, seed=train_args.seed
        )
        train_hf_dataset, eval_hf_dataset = (
            split_dataset["train"],
            split_dataset["test"],
        )
        print(f"Evaluation set size: {len(eval_hf_dataset)}")
    elif train_args.do_eval:
        print(
            "Evaluation requested but no eval split found/configured or train dataset too small to split. Skipping eval dataset."
        )

    print(f"The train dataset is: {train_hf_dataset}")
    print(f"The eval dataset is: {eval_hf_dataset}")

    raw_datasets = DatasetDict()
    raw_datasets["train"] = train_hf_dataset
    raw_datasets["validation"] = eval_hf_dataset

    return raw_datasets

def create_speech_finetuning_datasets(
    data_args: DataArguments, 
    train_args: CustomTrainingArguments, 
    speech_tokenizer: Any,
    text_tokenizer: Any,
    voice_encoder: Any,
    s3_sr: int,
    t3_config: T3Config,
    device: str
):
    raw_datasets = load_speech_dataset(data_args, train_args)
    print("Creating speech finetuning train dataset...")
    train_dataset = SpeechFineTuningDataset(
        data_args=data_args,
        speech_tokenizer=speech_tokenizer,
        text_tokenizer=text_tokenizer,
        voice_encoder=voice_encoder,
        s3_sr=s3_sr,
        t3_config=t3_config,
        hf_dataset=raw_datasets["train"],
        device=device
    )
    print("Creating speech finetuning eval dataset...")
    eval_hf = raw_datasets["validation"]
    eval_dataset = (
        SpeechFineTuningDataset(
            data_args=data_args,
            speech_tokenizer=speech_tokenizer,
            text_tokenizer=text_tokenizer,
            voice_encoder=voice_encoder,
            s3_sr=s3_sr,
            t3_config=t3_config,
            hf_dataset=eval_hf,
            device=device
        )
        if eval_hf is not None
        else None
    )
    print("Speech finetuning datasets created successfully.")
    return train_dataset, eval_dataset

def get_speech_data_collator(chatterbox_t3_config_instance: T3Config) -> SpeechDataCollator:
    print("Creating speech data collator...")
    data_collator = SpeechDataCollator(
        chatterbox_t3_config_instance,
        chatterbox_t3_config_instance.stop_text_token,
        chatterbox_t3_config_instance.stop_speech_token,
    )
    print("Speech data collator created successfully.")
    return data_collator
    