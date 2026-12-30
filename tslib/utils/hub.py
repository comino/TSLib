def load_forecaster(name, revision):
    """A pretrained model whose code comes with its weights, both as of one commit. That code runs on transformers 4.40
    and newer 4: older ones lack a class it imports, and version 5 loads it without an error and forecasts NaN."""
    import transformers
    if not (4, 40) <= tuple(int(part) for part in transformers.__version__.split('.')[:2]) < (5, 0):
        raise ImportError(f'{name} does not run on transformers {transformers.__version__}: pip install "transformers>=4.40,<5"')
    return transformers.AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True, revision=revision)
