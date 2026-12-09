import torch
from torch.utils.data import Dataset
from src.chatterbox.models.t3.modules.t3_config import T3Config
from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS
from src.schemas import DataArguments, CustomTrainingArguments
import datasets
from src.chatterbox.models.s3tokenizer import S3_SR
import librosa
import numpy as np
from src.chatterbox.tts import punc_norm
import torch.nn.functional as F
from typing import Any
from datasets import load_dataset, DatasetDict, Audio
import os
from dataclasses import dataclass


class SpeechFineTuningDataset(Dataset):
    def __init__(
        self,
        data_args: DataArguments,
        chatterbox_model: ChatterboxMultilingualTTS,
        t3_config: T3Config,
        hf_dataset: datasets.Dataset,
        device: str
    ):
        self.data_args = data_args
        self.chatterbox_model = chatterbox_model
        self.chatterbox_t3_config = t3_config
        self.dataset_source = hf_dataset

        self.text_tokenizer = chatterbox_model.tokenizer
        self.speech_tokenizer = chatterbox_model.s3gen.tokenizer
        self.voice_encoder = chatterbox_model.ve

        self.s3_sr = S3_SR
        self.enc_cond_audio_len_samples = int(
            data_args.audio_prompt_duration * self.s3_sr
        )

        self.device = device

    def __len__(self):
        return len(self.dataset_source)

    def _load_audio_text_from_item(self, idx):
        item = self.dataset_source[idx]
        text = item[self.data_args.text_column_name]
        audio_data = item[self.data_args.audio_column_name]

        if isinstance(audio_data, str):
            wav_array, original_sr = librosa.load(audio_data, sr=None, mono=True)
        elif (
            isinstance(audio_data, dict)
            and "array" in audio_data
            and "sampling_rate" in audio_data
        ):
            wav_array = audio_data["array"]
            original_sr = audio_data["sampling_rate"]
        else:
            print(
                f"Unexpected audio data format for item {idx}: {type(audio_data)}. Skipping."
            )
            return None, None

        if not isinstance(wav_array, np.ndarray):
            print(
                f"Audio array is not numpy for item {idx}: {type(wav_array)}. Skipping."
            )
            return None, None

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

        item_info_for_log = f"Item {idx} (text: '{text[:30]}...', audio_len: {len(wav_16k)}, audio_dtype: {wav_16k.dtype})"

        print(item_info_for_log)

        return wav_16k, text

    def __getitem__(self, idx) -> dict[str, torch.Tensor | float]:
        wav_16k, text = self._load_audio_text_from_item(idx)
        if wav_16k is None or text is None or len(wav_16k) == 0:
            return None

        try:
            speaker_emb_np = self.voice_encoder.embeds_from_wavs(
                [wav_16k], sample_rate=self.s3_sr
            )
            speaker_emb = torch.from_numpy(speaker_emb_np[0])
        except Exception as e:
            print(
                f"Error getting speaker embedding for item {idx}: {e}. Skipping."
            )
            return None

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

def load_eval_dataset(data_args: DataArguments, train_args: CustomTrainingArguments, raw_datasets_loaded: DatasetDict, train_hf_dataset: Dataset):
    print("Loading and processing eval dataset...")
    if train_args.do_eval:
        print(f"Loading eval split from Hugging Face Hub.")
        if (
            data_args.eval_split_name
            and data_args.eval_split_name in raw_datasets_loaded
        ):
            eval_hf_dataset = raw_datasets_loaded[data_args.eval_split_name]
        elif "validation" in raw_datasets_loaded:
            print("Using validation split from Hugging Face Hub.")
            eval_hf_dataset = raw_datasets_loaded["validation"]
        elif "test" in raw_datasets_loaded:
            print("Using test split from Hugging Face Hub.")
            eval_hf_dataset = raw_datasets_loaded["test"]
        elif (
            data_args.eval_split_size > 0 and len(train_hf_dataset) > 1
        ):  # Ensure dataset is splittable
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
        else:
            print(
                "Evaluation requested but no eval split found/configured or train dataset too small to split. Skipping eval dataset."
            )
            eval_hf_dataset = None
    else:
        eval_hf_dataset = None
    return eval_hf_dataset
    
def load_speech_dataset(data_args: DataArguments, train_args: CustomTrainingArguments):
    print("Loading and processing dataset...")
    raw_datasets = DatasetDict()
    print(
        f"Loading dataset '{data_args.dataset_name}' from Hugging Face Hub."
    )
    raw_datasets_loaded = load_dataset(
        data_args.dataset_name,
        cache_dir=train_args.cache_dir,
    )
    print(
        f"Dataset '{data_args.dataset_name}' loaded successfully from Hugging Face Hub."
    )
    print(f"The raw dataset is: {raw_datasets_loaded}")
    train_hf_dataset = raw_datasets_loaded[data_args.train_split_name]

    eval_hf_dataset = load_eval_dataset(data_args, train_args, raw_datasets_loaded, train_hf_dataset)
    print(f"The train dataset is: {train_hf_dataset}")
    print(f"The eval dataset is: {eval_hf_dataset}")
    
    return train_hf_dataset, eval_hf_dataset


def _create_speech_finetuning_datasets(
    data_args: DataArguments, train_args: CustomTrainingArguments, train_hf_dataset: Dataset, eval_hf_dataset: Dataset, chatterbox_model: ChatterboxMultilingualTTS, chatterbox_t3_config_instance: T3Config, device: str
):
    print("Creating speech finetuning train dataset...")
    train_dataset = SpeechFineTuningDataset(
        data_args,
        chatterbox_model,
        chatterbox_t3_config_instance,
        train_hf_dataset,
        device
    )
    print("Creating speech finetuning eval dataset...")
    print("Creating speech finetuning eval dataset...")
    eval_dataset = SpeechFineTuningDataset(
        data_args,
        chatterbox_model,
        chatterbox_t3_config_instance,
        eval_hf_dataset,
        device
    )
    print("Speech finetuning datasets created successfully.")
    return train_dataset, eval_dataset

def create_speech_finetuning_datasets(
    data_args: DataArguments, train_args: CustomTrainingArguments, chatterbox_model: ChatterboxMultilingualTTS, chatterbox_t3_config_instance: T3Config, device: str
):
    train_hf_dataset, eval_hf_dataset = load_speech_dataset(data_args, train_args)
    return _create_speech_finetuning_datasets(data_args, train_args, train_hf_dataset, eval_hf_dataset, chatterbox_model, chatterbox_t3_config_instance, device)

def get_speech_data_collator(chatterbox_t3_config_instance: T3Config) -> SpeechDataCollator:
    print("Creating speech data collator...")
    data_collator = SpeechDataCollator(
        chatterbox_t3_config_instance,
        chatterbox_t3_config_instance.stop_text_token,
        chatterbox_t3_config_instance.stop_speech_token,
    )
    print("Speech data collator created successfully.")
    return data_collator