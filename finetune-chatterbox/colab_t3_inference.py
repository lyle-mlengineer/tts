def inference_t3_modal(text: str, speaker_wav: str = "abel"):
    from pathlib import Path
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    import torchaudio as ta

    STORAGE_MOUNT = "chatterbox-out"
    CACHE_MOUNT = "chatterbox-cache"

    FINETUNED_MODEL_DIR = Path(f"{STORAGE_MOUNT}/chatterbox")
    print(f"Loading model from: {FINETUNED_MODEL_DIR}")
    model = ChatterboxMultilingualTTS.from_local(str(FINETUNED_MODEL_DIR), device="cpu")
    print("Model loaded successfully")

    reference = f"/content/tts/finetune-chatterbox/prompt_wavs/{speaker_wav}.wav"

    wav = model.generate(
        text=text,
        language_id="sw",
        audio_prompt_path=str(reference) if reference else None,
        exaggeration=0.5,
        cfg_weight=0.5,
        temperature=0.8,
        repetition_penalty=2.0,
        min_p=0.05,
        top_p=0.95,
    )
    print(f"Generated audio: {wav}")

    output_path = "output.wav"
    if speaker_wav:
        speaker_name = Path(speaker_wav).stem
        output_path = f"{speaker_name}.wav"
    ta.save(output_path, wav, model.sr)
    print(f"Saved audio to: {output_path}")
    return output_path

if __name__ == "__main__":
    res = inference_t3_modal("Habari yako, ninakaribia kujua nini unataka kusema.", "abel")
    print(res)
        