def load_forecaster(name):
    """A pretrained model whose code comes with its weights. That code was written for transformers 4: version 5 loads
    it without an error, and every forecast is NaN."""
    import transformers
    if int(transformers.__version__.split('.')[0]) > 4:
        raise ImportError(f'{name} needs transformers 4, not {transformers.__version__}: pip install "transformers<5"')
    return transformers.AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True)
