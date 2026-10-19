"""Model definitions, preprocessing and portable tokenization."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset
from torchvision import models, transforms
from PIL import Image, ImageOps

from .common import read_json, safe_relative_path, write_json


class WordTokenizer:
    def __init__(self, vocab_size: int = 8000, word2idx: dict | None = None):
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        self.vocab_size = vocab_size
        self.word2idx = word2idx or {"<PAD>": 0, "<UNK>": 1}

    def fit(self, texts) -> None:
        counts = Counter(word for text in texts for word in str(text).lower().split())
        # Stable ordering also makes ties independent of input container order.
        words = sorted(counts, key=lambda word: (-counts[word], word))[: self.vocab_size - 2]
        self.word2idx = {"<PAD>": 0, "<UNK>": 1, **{word: i + 2 for i, word in enumerate(words)}}

    def encode(self, text: str, max_length: int = 128) -> tuple[list[int], int]:
        if max_length < 1:
            raise ValueError("max_length must be positive.")
        ids = [self.word2idx.get(word, 1) for word in str(text).lower().split()[:max_length]] or [1]
        return ids + [0] * (max_length - len(ids)), len(ids)

    def save(self, path: Path) -> None:
        write_json(path, {"vocab_size": self.vocab_size, "word2idx": self.word2idx})

    @classmethod
    def load(cls, path: Path) -> "WordTokenizer":
        payload = read_json(path)
        mapping = payload["word2idx"]
        if mapping.get("<PAD>") != 0 or mapping.get("<UNK>") != 1:
            raise ValueError("Invalid tokenizer special tokens.")
        if set(mapping.values()) != set(range(len(mapping))):
            raise ValueError("Tokenizer IDs must be contiguous and unique.")
        return cls(payload["vocab_size"], mapping)


class BiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 5,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.fc(self.dropout(torch.cat([hidden[-2], hidden[-1]], dim=1)))


def image_transforms(training: bool = False, size: int = 224):
    steps = [transforms.Resize((size, size))]
    if training:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    return transforms.Compose(
        steps + [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )


def make_resnet(name: str, num_classes: int = 4, dropout: float = 0.5, pretrained: bool = False) -> nn.Module:
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
    elif name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
    else:
        raise ValueError(f"Unknown MRI model: {name}")
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


class ImageDataset(Dataset):
    def __init__(self, frame, root: Path, training: bool = False, size: int = 224, gan: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.root = Path(root)
        self.gan = gan
        if gan:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((64, 64)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5] * 3, [0.5] * 3),
                ]
            )
        else:
            self.transform = image_transforms(training, size)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        from .data import MRI_CLASSES

        row = self.frame.iloc[index]
        with Image.open(safe_relative_path(self.root, row["relative_path"])) as source:
            image = self.transform(ImageOps.exif_transpose(source).convert("RGB"))
        return {
            "image": image,
            "labels": torch.tensor(MRI_CLASSES.index(row["label"])),
            "row_id": torch.tensor(index),
        }


class TextDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length: int = 128, transformer: bool = False):
        from .data import NLP_CLASSES

        self.frame = frame.reset_index(drop=True)
        self.transformer = transformer
        self.labels = [NLP_CLASSES.index(label) for label in self.frame["label"]]
        if transformer:
            self.encodings = tokenizer(
                self.frame["text"].tolist(),
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        else:
            values = [tokenizer.encode(text, max_length) for text in self.frame["text"]]
            self.encodings = {
                "input_ids": torch.tensor([v[0] for v in values]),
                "lengths": torch.tensor([v[1] for v in values]),
            }

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            **{key: value[index] for key, value in self.encodings.items()},
            "labels": torch.tensor(self.labels[index]),
            "row_id": torch.tensor(index),
        }


class Generator(nn.Module):
    """64 x 64 upsample-and-convolution GAN, matching the legacy generator architecture."""

    def __init__(self, latent_dim: int = 100):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 8 * 8)
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.conv_blocks(self.fc(z).view(z.shape[0], 512, 8, 8))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for source, target in [(3, 64), (64, 128), (128, 256), (256, 512)]:
            blocks.extend(
                [
                    nn.utils.spectral_norm(nn.Conv2d(source, target, 3, stride=2, padding=1)),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Dropout2d(0.25),
                ]
            )
        self.conv_blocks = nn.Sequential(*blocks)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(512 * 4 * 4, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv_blocks(image))
