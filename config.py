def get_config() -> dict:
    """
    Returns:
        A static dictionary of project configuration variables:
            seed (int): random seed, for reproducibility
            dataset_name (str): Hugging Face dataset id
            validation_fraction (float): share of the official train split held out for validation
            context_size (int): maximum review length in tokens (longer reviews are truncated)
            vocab_size (int): maximum number of words in the tokenizer vocabulary
            min_frequency (int): minimum number of occurrences for a word to enter the vocabulary
            tokenizer_file (str): where the trained tokenizer is saved
    """
    return {
        "seed": 0,
        "dataset_name": "stanfordnlp/imdb",
        "validation_fraction": 0.1,
        "context_size": 256,
        "vocab_size": 20000,
        "min_frequency": 2,
        "tokenizer_file": "tokenizer.json",
    }
