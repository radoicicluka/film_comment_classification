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

def length_report(tokenizer: Tokenizer, dataset: HFDataset, context_size: int) -> None:
    lengths = sorted(len(enc.ids) for enc in tokenizer.encode_batch(dataset["text"]))
    n = len(lengths)

    def percentile(p):
        return lengths[min(n - 1, int(p / 100 * n))]

    truncated = sum(length > context_size - 1 for length in lengths)
    print(f"Review length in tokens: mean {sum(lengths) / n:.0f}, median {percentile(50)}, "
          f"90th percentile {percentile(90)}, max {lengths[-1]}")
    print(f"Reviews longer than context_size={context_size}: {truncated / n:.1%}")


if __name__ == "__main__":
    config = get_config()

    train_ds, val_ds, test_ds = load_imdb(config)
    print(f"Train: {len(train_ds)}, validation: {len(val_ds)}, test: {len(test_ds)}")
    for name, ds in [("train", train_ds), ("validation", val_ds), ("test", test_ds)]:
        positives = sum(ds["label"])
        print(f"  {name}: {positives} positive, {len(ds) - positives} negative")

    tokenizer = get_or_build_tokenizer(config, train_ds, force_rewrite=True)
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Special token ids: { {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS} }")

    example = train_ds[0]["text"]
    encoding = tokenizer.encode(example)
    print(f"\nExample review (label {train_ds[0]['label']}): {example[:200]}...")
    print(f"Tokens: {encoding.tokens[:30]}")
    print(f"Ids:    {encoding.ids[:30]}")
    unk_share = encoding.ids.count(tokenizer.token_to_id("[UNK]")) / len(encoding.ids)
    print(f"Unknown-word share in this review: {unk_share:.1%}\n")

    length_report(tokenizer, train_ds, config["context_size"])