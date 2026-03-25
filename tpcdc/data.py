"""
data.py — CIFAR-10 loading and augmentation pipelines for TPCDC.

Two distinct pipelines:
  - simclr_transform : two augmented views for contrastive pretraining
  - eval_transform   : augmented transform for downstream classifier training
  - test_transform   : deterministic transform for embedding extraction / evaluation
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as T


# CIFAR-10 channel statistics
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)


def _pin_memory(device):
    """pin_memory is only supported on CUDA, not MPS or CPU."""
    return device.type == "cuda" if isinstance(device, torch.device) else False


class TwoViewDataset(Dataset):
    """Returns two independently augmented views of each sample (for SimCLR)."""

    def __init__(self, base_dataset, transform):
        self.base = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        return self.transform(img), self.transform(img), label


class SimpleDataset(Dataset):
    """Wraps a base dataset with a given transform (single view, no shuffle assumed)."""

    def __init__(self, base_dataset, transform):
        self.base = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        return self.transform(img), label


class LabeledSubset(Dataset):
    """Indexes into a base dataset by a list of indices, applies a transform."""

    def __init__(self, base_dataset, indices, transform):
        self.base = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, label = self.base[self.indices[i]]
        return self.transform(img), label


def simclr_transform():
    """
    Augmentation pipeline from Appendix F.1:
    random resized crop, horizontal flip, colour jitter, random grayscale.
    Applied independently twice inside TwoViewDataset to produce two views.
    """
    return T.Compose([
        T.RandomResizedCrop(32, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def eval_transform():
    """Augmented transform for downstream classifier training."""
    return T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def test_transform():
    """Deterministic transform for embedding extraction and test evaluation."""
    return T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_cifar10(data_root="./data"):
    """
    Returns:
      train_raw   : base training set with no transform applied (PIL images)
      test_loader : DataLoader over the 10k test images
    """
    train_raw = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=None
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=test_transform()
    )
    test_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False, num_workers=2
    )
    return train_raw, test_loader


def get_simclr_loader(train_raw, batch_size=512, num_workers=2, device=None):
    """DataLoader returning two augmented views per sample (for SimCLR training)."""
    dataset = TwoViewDataset(train_raw, simclr_transform())
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True, pin_memory=_pin_memory(device)
    )


def get_embedding_loader(train_raw, batch_size=512, num_workers=2, device=None):
    """DataLoader for extracting embeddings — single deterministic view, no shuffle."""
    dataset = SimpleDataset(train_raw, test_transform())
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=_pin_memory(device)
    )


def get_labeled_loader(train_raw, indices, batch_size=64, num_workers=2, device=None):
    """DataLoader over a small labeled subset for downstream classifier training."""
    dataset = LabeledSubset(train_raw, indices, eval_transform())
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=_pin_memory(device)
    )
