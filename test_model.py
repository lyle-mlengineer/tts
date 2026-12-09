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

def test_model():
    from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS
    import torchaudio
    from IPython.display import Audio

    FINETUNED_DIR = f"{OUTPUT_DIR}/{MODEL_DIR}"

    finetuned = ChatterboxMultilingualTTS.from_checkpoint(FINETUNED_DIR, DEVICE)

    sample = finetuned.generate(
        "Habari yako, hii ni sauti iliyofunzwa kwa data yangu ya Kiswahili.",
        language_id=LANGUAGE_CODE,
        audio_prompt_path="kibe.wav" if os.path.exists("kibe.wav") else None,
        exaggeration=EXAGGERATION,
        cfg_weight=CFG_WEIGHT,
    )
    torchaudio.save("finetuned-sample.wav", sample, finetuned.sr)
    return "finetuned-sample.wav"

def display_audio(filename):
    display(Audio(filename))

if __name__ == "main":
    display_audio(test_model())