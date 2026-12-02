from pathlib import Path
from typing import Iterator, Tuple

from datasets import Dataset as HFDataset, load_dataset
from tokenizers import Tokenizer, normalizers
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer

from config import get_config

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]"]

"""
[PAD] fills empty positions so all reviews in a batch have the same length.
[UNK] stands for any word that isn't in the vocabulary.
[CLS] goes at the start of every review. The model learns to collect the
"""


def load_imdb(config) -> Tuple[HFDataset, HFDataset, HFDataset]:
    raw = load_dataset(config["dataset_name"])

    split = raw["train"].train_test_split(
        test_size=config["validation_fraction"],
        seed=config["seed"],
        stratify_by_column="label",
    )
    return split["train"], split["test"], raw["test"]


# train_ds, val_ds, test_ds = load_imdb(get_config())
# print(len(train_ds), len(val_ds), len(test_ds))
# print(train_ds[0])


def get_all_texts(dataset: HFDataset, batch_size: int = 1000) -> Iterator[list]:
    for i in range(0, len(dataset), batch_size):
        yield dataset[i : i + batch_size]["text"]


def get_or_build_tokenizer(config, dataset: HFDataset, force_rewrite: bool = False) -> Tokenizer:
    tokenizer_path = Path(config["tokenizer_file"])

    if tokenizer_path.exists() and not force_rewrite:
        return Tokenizer.from_file(str(tokenizer_path))

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.Replace("<br />", " "),
        normalizers.Lowercase(),
    ])
    tokenizer.pre_tokenizer = Whitespace()

    trainer = WordLevelTrainer(
        vocab_size=config["vocab_size"],
        min_frequency=config["min_frequency"],
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.train_from_iterator(get_all_texts(dataset), trainer=trainer, length=len(dataset))
    tokenizer.save(str(tokenizer_path))
    return tokenizer


# config = get_config()
# train_ds, val_ds, test_ds = load_imdb(config)
# tok = get_or_build_tokenizer(config, train_ds, force_rewrite=True)
# print(tok.get_vocab_size())
# print(tok.encode("This movie was GREAT!<br />Loved it. BBBBB").tokens)
