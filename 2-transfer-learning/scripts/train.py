import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torchvision.models import ResNet18_Weights
from torch.utils.data import Subset, DataLoader

import argparse
import json
import random
import time
from pathlib import Path

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def now(device):
    """GPU work is asynchronous: wait for it before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


# Data Functions

def get_dataloaders(subset_data, data_dir, batch_size=64):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    full_train = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=transform)
    full_test = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=transform)

    train_sub = Subset(full_train, subset_data["train_indices"])
    test_sub = Subset(full_test, subset_data["test_indices"])

    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_sub, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

# Model and Training functions

def setup_model(mode="pretrained", freeze_blocks=None):
    if mode == "pretrained":
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
    else:
        model = models.resnet18(weights=None)

    model.fc = nn.Linear(512, 10)

    if freeze_blocks:
        for name, param in model.named_parameters():
            if any(name.startswith(block) for block in freeze_blocks):
                param.requires_grad = False

    return model

def set_train_mode(model, freeze_blocks):
    """Train mode, except BatchNorm in frozen blocks, which keeps its ImageNet statistics.

    model.train() switches every layer back to train mode, so this has to run
    at the start of each epoch rather than once when the model is built.
    """
    model.train()
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d) and any(name.startswith(b) for b in freeze_blocks):
            module.eval()

def train_one_epoch(model, loader, optimizer, criterion, device, scaler, use_amp, freeze_blocks=()):
    set_train_mode(model, freeze_blocks)
    running_loss, correct, total = 0.0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        
        # Optional automatic mixed precision
        with torch.amp.autocast('cuda', enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100.0 * correct / total

def measure_latency(model, device, repetitions=10):
    model.eval()
    dummy_input = torch.randn(100, 3, 224, 224).to(device)
    with torch.no_grad():
        for _ in range(3):  # warm-up
            model(dummy_input)

        start_time = now(device)
        for _ in range(repetitions):
            model(dummy_input)
        return ((now(device) - start_time) / repetitions) * 1000

# MAIN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--init", type=str, choices=["scratch", "pretrained"], default="pretrained")
    parser.add_argument("--freeze", nargs="*", default=[])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--amp", action="store_true", help="use automatic mixed precision")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    run_name = f"{args.run_id}_s{args.seed}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ROOT = Path(__file__).resolve().parent.parent
    
    with open(ROOT / "data" / "subset.json", "r") as f:
        subset_meta = json.load(f)

    model = setup_model(mode=args.init, freeze_blocks=args.freeze).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    train_loader, test_loader = get_dataloaders(subset_meta, ROOT / "data" / "raw")
    
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)

    # Training
    start_train_time = now(device)
    for epoch in range(args.epochs):
        loss, acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, args.amp, args.freeze)
        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {loss:.4f} | Train Acc: {acc:.2f}%")
    
    train_time_total = now(device) - start_train_time

    # Final measurements
    latency_ms = measure_latency(model, device)
    
    model.eval()
    correct = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
    
    final_acc = correct / len(subset_meta["test_indices"])
    
    # Checkpoint
    model_path = ROOT / "models" / f"{run_name}.pt"
    model_path.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), model_path)

    # Registry
    run_data = {
        "run_id": args.run_id,
        "seed": args.seed,
        "init": args.init,
        "frozen_layers": args.freeze,
        "epochs": args.epochs,
        "optimizer": "Adam",
        "lr": 0.001,
        "batch_size": 64,
        "image_size": 224,
        "optimizations": ["amp"] if args.amp else [],
        "accuracy": final_acc,
        "train_time_s": train_time_total,
        "inference_time_ms": latency_ms,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "device": str(device),
        "model_path": str(model_path.relative_to(ROOT)),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }

    reg_path = ROOT / "registry" / f"{run_name}.json"
    reg_path.parent.mkdir(exist_ok=True)
    with open(reg_path, "w") as f:
        json.dump(run_data, f, indent=2)

    print(f"\n--- {run_name} done ---")
    print(f"Accuracy: {final_acc*100:.2f}% | Latency: {latency_ms:.2f}ms")

if __name__ == "__main__":
    main()
