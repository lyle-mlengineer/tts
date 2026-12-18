MODEL_FILES = (
    "ve.pt",
    "t3_mtl23ls_v2.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
    "Cangjie5_TC.json"
)

def push_model_to_hub(
    model_dir: str | os.PathLike[str],
    config: Optional[HubPushConfig] = None,
    *,
    repo_id: Optional[str] = None,
    token: Optional[str] = None,
    private: Optional[bool] = True,
    metrics: Optional[Mapping[str, Any]] = None,
) -> HubPushResult:
    """Upload a fine-tuned checkpoint directory to the Hugging Face Hub.

    Args:
        model_dir: Local checkpoint directory produced by the training run.
        config: Push configuration. When omitted one is built from ``repo_id``.
        repo_id: Convenience override for ``config.repo_id``.
        token: Convenience override for ``config.token``; falls back to the environment
            and then to a Google Colab notebook secret named ``HF_TOKEN``.
        private: Convenience override for ``config.private``.
        metrics: Optional evaluation metrics folded into the generated model card.

    Returns:
        A :class:`HubPushResult` describing the repository and uploaded files.

    Raises:
        FileNotFoundError: If the checkpoint directory or the fine-tuned weights are missing.
        RuntimeError: If no Hugging Face token can be found and one is required.
    """
    if config is None:
        if not repo_id:
            raise ValueError("Either a HubPushConfig or a repo_id must be provided.")
        config = HubPushConfig(repo_id=repo_id)
    if repo_id:
        config.repo_id = repo_id
    if token:
        config.token = token
    if private is not None:
        config.private = private
    if metrics:
        config.metrics = dict(metrics)

    checkpoint_dir = Path(model_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_dir.resolve()}. Train the model first."
        )

    missing = [name for name in MODEL_FILES if not (checkpoint_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing fine-tuned weights in {checkpoint_dir}: {missing}. "
            "Expected a directory produced by save_trained_model()."
        )

    commit_message = _default_commit_message(config)

    model_card_path: Optional[Path] = None
    if config.write_card:
        card = render_model_card(
            config.repo_id,
            model_name=config.model_name,
            base_model=config.base_model,
            languages=config.languages,
            datasets=config.datasets,
            license=config.license,
            language_name=config.language_name,
            training_summary=config.training_summary,
            metrics=config.metrics,
            model_dir=checkpoint_dir,
            authors=config.authors,
            contact=config.contact,
            generation_example=config.generation_example,
            benchmark_table=config.benchmark_table,
            extra_sections=config.extra_sections,
        )
        model_card_path = write_model_card(checkpoint_dir, card)
        print(f"Model card written to {model_card_path}")

    repo_url = f"https://huggingface.co/{config.repo_id}"

    from huggingface_hub import create_repo, upload_folder

    print(f"Creating (or reusing) Hugging Face model repository: {config.repo_id}")
    create_repo(
        repo_id=config.repo_id,
        repo_type="model",
        private=config.private,
        exist_ok=True,
        token=config.token,
    )
    print(f"Repository ready: {repo_url}")

    print(f"Uploading {len(files)} files to {repo_url} ...")
    upload_folder(
        repo_id=config.repo_id,
        repo_type="model",
        folder_path=str(checkpoint_dir),
        path_in_repo=config.path_in_repo,
        commit_message=commit_message,
        token=config.token,
    )
    print(f"Uploaded fine-tuned Chatterbox TTS checkpoint to {repo_url}")

    return HubPushResult(
        repo_id=config.repo_id,
        repo_url=repo_url,
        uploaded_files=[f for f in checkpoint_dir.iterdir() if f.is_file()],
        model_card_path=model_card_path,
        commit_message=commit_message,
    )