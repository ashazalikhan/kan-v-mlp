#!/usr/bin/env python3
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from datasets.loaders import get_loaders
from models.kan import KAN
from models.mlp import MLP


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(
    model_name: str,
    dataset: str,
    activation: str,
    freeze_activation: bool = False,
    activation_init: float | None = None,
) -> nn.Module:
    if dataset == "mnist":
        mlp_sizes = [784, 64, 10]
        kan_sizes = [784, 64, 10]
    else:
        mlp_sizes = [2, 64, 64, 1]
        kan_sizes = [2, 5, 1]

    if model_name == "kan":
        return KAN(kan_sizes)
    if model_name == "mlp_relu":
        return MLP(mlp_sizes, activation_mode="relu")
    if model_name == "mlp_shared":
        return MLP(
            mlp_sizes,
            activation_mode="shared",
            activation_name=activation,
            freeze_activation=freeze_activation,
            activation_init=activation_init,
        )
    if model_name == "mlp_layer":
        return MLP(
            mlp_sizes,
            activation_mode="layer",
            activation_name=activation,
            freeze_activation=freeze_activation,
            activation_init=activation_init,
        )
    if model_name == "mlp_neuron":
        return MLP(
            mlp_sizes,
            activation_mode="neuron",
            activation_name=activation,
            freeze_activation=freeze_activation,
            activation_init=activation_init,
        )
    raise ValueError(f"Unknown model: {model_name}")


def evaluate(model, loader, criterion, device) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if y.dtype != torch.long:
                y = y.float()
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
    return total_loss / max(n, 1)


def train_one_batch(model, x, y, criterion, optimizer, device, dataset: str):
    model.train()
    x, y = x.to(device), y.to(device)
    if dataset == "func":
        y = y.float()
    optimizer.zero_grad()
    out = model(x)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def print_activation_knobs(model: nn.Module, model_name: str, activation: str) -> None:
    if model_name not in ("mlp_shared", "mlp_layer", "mlp_neuron"):
        return
    param_attr = {"leakyrelu": "alpha", "swish": "beta", "mish": "gamma"}[activation]

    def knob_tensor(act: nn.Module) -> torch.Tensor:
        return getattr(act, param_attr).detach().cpu().reshape(-1)

    if model.activation_mode == "shared":
        v = knob_tensor(model.shared_act).item()
        print(f"  activation_knob={v:.6f}")
        return

    tensors = [knob_tensor(act) for act in model.layer_acts]
    if model.activation_mode == "neuron":
        all_v = torch.cat(tensors)
        print(
            f"  activation_knob mean={all_v.mean().item():.6f} "
            f"min={all_v.min().item():.6f} max={all_v.max().item():.6f}"
        )
        return

    vals = [t.item() for t in tensors]
    print(f"  activation_knobs={vals}")


def append_csv(path: Path, row: dict) -> None:
    fieldnames = [
        "model",
        "dataset",
        "seed",
        "activation",
        "final_test_metric",
        "best_val_metric",
        "param_count",
        "training_minutes",
    ]
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        choices=["kan", "mlp_relu", "mlp_shared", "mlp_layer", "mlp_neuron"],
    )
    parser.add_argument("--dataset", required=True, choices=["mnist", "func"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--activation",
        default="swish",
        choices=["leakyrelu", "swish", "mish"],
        help="Learnable activation type (MLP learnable variants only)",
    )
    parser.add_argument(
        "--freeze-activation",
        action="store_true",
        help="Freeze learnable activation knob(s) at their initial value(s)",
    )
    parser.add_argument(
        "--activation-init",
        type=float,
        default=None,
        help="Initial value for learnable activation knob(s); default depends on activation type",
    )
    parser.add_argument("--out", type=Path, default=Path("results.csv"))
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Train on 10 batches only to verify the pipeline",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_loaders(
        args.dataset, batch_size=128, seed=args.seed
    )
    model = build_model(
        args.model,
        args.dataset,
        args.activation,
        freeze_activation=args.freeze_activation,
        activation_init=args.activation_init,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    if args.dataset == "mnist":
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    activation_log = ""
    if args.model in ("mlp_shared", "mlp_layer", "mlp_neuron"):
        activation_log = args.activation

    best_val = float("inf")
    max_batches = 10 if args.smoke else None
    batches_done = 0
    stop_training = False

    t0 = time.perf_counter()

    for epoch in range(args.epochs):
        for x, y in train_loader:
            train_one_batch(model, x, y, criterion, optimizer, device, args.dataset)
            batches_done += 1
            if max_batches is not None and batches_done >= max_batches:
                stop_training = True
                break

        val_loss = evaluate(model, val_loader, criterion, device)
        best_val = min(best_val, val_loss)
        print(f"epoch {epoch + 1}/{args.epochs}  val_loss={val_loss:.6f}")
        print_activation_knobs(model, args.model, args.activation)

        if stop_training:
            break

    training_minutes = (time.perf_counter() - t0) / 60.0

    test_metric = evaluate(model, test_loader, criterion, device)
    print(f"test_metric={test_metric:.6f}  best_val={best_val:.6f}  params={param_count}")

    append_csv(
        args.out,
        {
            "model": args.model,
            "dataset": args.dataset,
            "seed": args.seed,
            "activation": activation_log,
            "final_test_metric": test_metric,
            "best_val_metric": best_val,
            "param_count": param_count,
            "training_minutes": round(training_minutes, 4),
        },
    )


if __name__ == "__main__":
    main()
