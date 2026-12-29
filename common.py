"""Shared code for PUSL3123 Assessment 2. Everyone imports this file."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

SEED = 42
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=SEED):
    """Make random choices repeat. Call this before building each model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_transform(extra=()):
    """Preprocessing. 'extra' is only for augmentation on training images."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        *extra,
        transforms.ToTensor(),                # pixels become 0 to 1
        transforms.Normalize((0.5,), (0.5,)), # then -1 to 1
    ])


def get_loaders(data_dir, augment=()):
    """Return (train_loader, val_loader, class_names). 80% train, 20% validation."""
    folder = Path(data_dir) / "train"
    train_data = datasets.ImageFolder(folder, transform=make_transform(augment))
    val_data = datasets.ImageFolder(folder, transform=make_transform())

    # Same split every time, with the same class mix in both parts
    train_idx, val_idx = train_test_split(
        np.arange(len(train_data)), test_size=0.2,
        stratify=train_data.targets, random_state=SEED)

    train_loader = DataLoader(
        Subset(train_data, train_idx), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(
        Subset(val_data, val_idx), batch_size=BATCH_SIZE, num_workers=2)
    return train_loader, val_loader, train_data.classes


def get_test_loader(data_dir):
    """FINAL evaluation only. Never use this to make choices."""
    test_data = datasets.ImageFolder(Path(data_dir) / "test", transform=make_transform())
    return DataLoader(test_data, batch_size=BATCH_SIZE, num_workers=2)


def get_class_weights(train_loader):
    """Bigger weights for rare classes (for the class weights experiment)."""
    subset = train_loader.dataset
    labels = np.array(subset.dataset.targets)[subset.indices]
    counts = np.bincount(labels)
    weights = len(labels) / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def run_epoch(model, loader, loss_fn, optimiser=None):
    """One pass over the data. Trains only if an optimiser is given."""
    training = optimiser is not None
    model.train(training)
    total_loss, truths, guesses = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            if training:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total_loss += loss.item() * len(labels)
            truths += labels.tolist()
            guesses += outputs.argmax(1).tolist()
    return total_loss / len(truths), truths, guesses


def train_model(model, train_loader, val_loader, optimiser, save_path,
                epochs=30, loss_fn=None):
    """Train, keep the best model (by validation accuracy), return the history."""
    model.to(DEVICE)
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    plain_loss = nn.CrossEntropyLoss()  # same validation loss for every experiment
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best = -1.0
    for epoch in range(epochs):
        train_loss, t, g = run_epoch(model, train_loader, loss_fn, optimiser)
        val_loss, vt, vg = run_epoch(model, val_loader, plain_loss)
        train_acc, val_acc = accuracy_score(t, g), accuracy_score(vt, vg)
        for key, value in zip(history, (train_loss, val_loss, train_acc, val_acc)):
            history[key].append(value)
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), save_path)
        print(f"Epoch {epoch + 1}: train acc {train_acc:.3f}, val acc {val_acc:.3f}")
    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    return history


def evaluate(model, loader):
    """Accuracy, precision, recall and confusion matrix."""
    model.to(DEVICE)
    _, truths, guesses = run_epoch(model, loader, nn.CrossEntropyLoss())
    return {
        "accuracy": accuracy_score(truths, guesses),
        "precision": precision_score(truths, guesses, average="macro", zero_division=0),
        "recall": recall_score(truths, guesses, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(truths, guesses).tolist(),
    }


def save_results(path, results):
    """Save numbers to a JSON file so the report matches the notebooks."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
