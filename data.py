from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset

from datasets import Dataset as HFDataset, load_dataset
from tokenizers import Regex, Tokenizer, normalizers, pre_tokenizers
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
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.WhitespaceSplit(),
        pre_tokenizers.Split(Regex(r"\w+(?:'\w+)*|[^\w\s]+"), behavior="isolated"),
    ])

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


class IMDBDataset(TorchDataset):
    def __init__(self, dataset: HFDataset, tokenizer: Tokenizer, context_size: int, truncation: str = "head") -> None:
        super().__init__()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.context_size = context_size
        self.truncation = truncation

        self.cls_id = tokenizer.token_to_id("[CLS]")
        self.pad_id = tokenizer.token_to_id("[PAD]")

    def __len__(self) -> int:
        return len(self.dataset)

    def truncate(self, ids: List[int]) -> List[int]:
        max_tokens = self.context_size - 1
        if len(ids) <= max_tokens:
            return ids
        if self.truncation == "head":
            return ids[:max_tokens]
        raise ValueError(f"Unknown truncation strategy: {self.truncation}")

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.dataset[index]

        ids = self.tokenizer.encode(item["text"]).ids
        ids = [self.cls_id] + self.truncate(ids)

        num_padding = self.context_size - len(ids)
        input_ids = torch.tensor(ids + [self.pad_id] * num_padding, dtype=torch.int64)

        return {
            "input_ids": input_ids,
            "mask": input_ids != self.pad_id,
            "label": torch.tensor(item["label"], dtype=torch.int64),
            "text": item["text"],
        }


def get_dataloaders(config) -> Tuple[DataLoader, DataLoader, DataLoader, Tokenizer]:
    train_ds, val_ds, test_ds = load_imdb(config)
    tokenizer = get_or_build_tokenizer(config, train_ds)

    def make(ds):
        return IMDBDataset(ds, tokenizer, config["context_size"], config["truncation"])

    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(make(train_ds), batch_size=config["batch_size"], shuffle=True, generator=generator)
    val_loader = DataLoader(make(val_ds), batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(make(test_ds), batch_size=config["batch_size"], shuffle=False)
    return train_loader, val_loader, test_loader, tokenizer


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

    train_loader, val_loader, test_loader, tokenizer = get_dataloaders(config)
    batch = next(iter(train_loader))
    print(f"\nBatches: train {len(train_loader)}, validation {len(val_loader)}, test {len(test_loader)}")
    print(f"input_ids: {tuple(batch['input_ids'].shape)} {batch['input_ids'].dtype}")
    print(f"mask:      {tuple(batch['mask'].shape)} {batch['mask'].dtype}")
    print(f"label:     {tuple(batch['label'].shape)} {batch['label'].tolist()[:16]}")
    print(f"First review starts with: {batch['input_ids'][0, :10].tolist()}")
    print(f"Real tokens per review:   {batch['mask'].sum(dim=1).tolist()[:16]}")

    example = train_ds[0]["text"]
    encoding = tokenizer.encode(example)
    print(f"\nExample review (label {train_ds[0]['label']}): {example[:200]}...")
    print(f"Tokens: {encoding.tokens[:30]}")
    print(f"Ids:    {encoding.ids[:30]}")
    unk_share = encoding.ids.count(tokenizer.token_to_id("[UNK]")) / len(encoding.ids)
    print(f"Unknown-word share in this review: {unk_share:.1%}\n")

    length_report(tokenizer, train_ds, config["context_size"])