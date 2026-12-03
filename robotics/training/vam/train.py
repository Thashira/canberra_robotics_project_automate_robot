import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from robotics.models.vam.model import VAM
from robotics.training.vam.dataset import VAMDataset
from robotics.training.vam.normalization import StateNormalizer
from robotics.training.vam.split import EpisodeSplitter
from robotics.training.vam.loss import VAMLoss

def run_epoch(model, loader, criterion, device, optimizer=None):

    training = optimizer is not None
    model.train(training)

    totals = torch.zeros(5, device=device)
    num_samples = 0

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    for batch in loader:

        batch = {
            key: value.to(device, non_blocking=True)
            for key, value in batch.items()
        }

        images = batch["image"]
        states = batch["state"]
        targets = batch["actions"]

        batch_size = images.shape[0]

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16
            ):
                motion, gripper = model(images, states)

            total, motion_loss, gripper_loss = criterion(
                motion.float(),
                gripper.float(),
                targets
            )

            if not torch.isfinite(total):
                raise RuntimeError("Non-finite loss detected")

            if training:
                total.backward()
                optimizer.step()

        with torch.no_grad():

            motion_mae = (
                motion.float() - targets[..., :6]
            ).abs().mean()

            gripper_accuracy = (
                (gripper >= 0) == (targets[..., -1:] > 0)
            ).float().mean()

            metrics = torch.stack([
                total.detach(),
                motion_loss.detach(),
                gripper_loss.detach(),
                motion_mae,
                gripper_accuracy
            ])

            totals += metrics * batch_size

        num_samples += batch_size

    if num_samples == 0:
        raise RuntimeError("Empty DataLoader")

    averages = (totals / num_samples).cpu().tolist()

    return dict(zip(
        [
            "loss",
            "motion_loss",
            "gripper_loss",
            "motion_mae",
            "gripper_accuracy"
        ],
        averages
    ))

def prepare_data(args, output, device):

    full = VAMDataset(root=args.root)

    splitter = EpisodeSplitter(seed=args.seed)

    splits = splitter.split(full.episodes)

    splitter.save(output / "splits.json")

    train = VAMDataset(
        root=args.root,
        episode_name=splits["train"]
    )

    validation = VAMDataset(
        root=args.root,
        episode_name=splits["validation"]
    )

    train_states = np.stack([
        train.get_episode(ep)["states"][step]
        for ep, frame, step in train.samples
    ])

    normalizer = StateNormalizer()
    normalizer.fit(train_states)

    normalizer.save(output / "normalization.npz")

    train.normalizer = normalizer
    validation.normalizer = normalizer

    settings = {
        "batch_size": args.batch_size,
        "num_workers": 0,
        "pin_memory": device.type == "cuda",
        "drop_last": False
    }

    train_loader = DataLoader(
        train,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        **settings
    )

    val_loader = DataLoader(
        validation,
        shuffle=False,
        **settings
    )

    print("Training samples:", len(train))
    print("Validation samples:", len(validation))

    return train_loader, val_loader

def train(args):

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    train_loader, val_loader = prepare_data(
        args, output, device
    )

    model = VAM().to(device)

    # criterion = VAMLoss(gripper_weight=1.0)
    criterion = VAMLoss(
    gripper_weight=1.0,
    active_motion_weight=args.active_motion_weight
)

    val_criterion = VAMLoss(
        gripper_weight=1.0,
        active_motion_weight=1.0
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr
    )

    best_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            val_criterion,
            device
        )

        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics
        })

        improved = val_metrics["loss"] < best_loss

        if improved:
            best_loss = val_metrics["loss"]

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_loss,
            "config": vars(args).copy(),
            "history": history
        }

        torch.save(checkpoint, output / "last.pt")

        if improved:
            torch.save(checkpoint, output / "best.pt")

        with open(output / "history.json", "w") as f:
            json.dump(history, f, indent=4)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_metrics['loss']:.6f} | "
            f"Val Loss: {val_metrics['loss']:.6f} | "
            f"Val MAE: {val_metrics['motion_mae']:.6f} | "
            f"Gripper Acc: "
            f"{val_metrics['gripper_accuracy']:.2%}"
        )

    print("\nTraining completed")
    print("Best validation loss:", best_loss)
    print("Results saved to:", output)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="datasets/processed/demonstrations"
    )

    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--active-motion-weight",type=float,default=1.0)

    args = parser.parse_args()

    if (not np.isfinite(args.active_motion_weight) or args.active_motion_weight <= 0):
        parser.error("Active motion weight must be finite and positive")

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")

    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive")

    train(args)