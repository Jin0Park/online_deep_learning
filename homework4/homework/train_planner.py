import argparse
import torch
import torch.nn.functional as F

from .models import (
    MLPPlanner,
    TransformerPlanner,
    CNNPlanner,
    save_model,
)
from .datasets.road_dataset import load_data
from .metrics import PlannerMetric


MODEL_FACTORY = {
    "mlp_planner": MLPPlanner,
    "transformer_planner": TransformerPlanner,
    "cnn_planner": CNNPlanner,
}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def masked_loss(preds, targets, mask, lateral_weight=1.0):
    loss = F.smooth_l1_loss(preds, targets, reduction="none")

    # Coordinate 0: longitudinal
    # Coordinate 1: lateral
    weights = torch.tensor(
        [1.0, lateral_weight],
        device=preds.device,
        dtype=preds.dtype,
    )

    loss = loss * weights
    loss = loss * mask.unsqueeze(-1).float()

    return loss.sum() / (
        mask.sum() * weights.sum()
    ).clamp(min=1)


def get_model_input(batch, model_name, device):
    if model_name in ("mlp_planner", "transformer_planner"):
        return {
            "track_left": batch["track_left"].to(device),
            "track_right": batch["track_right"].to(device),
        }
    return {"image": batch["image"].to(device)}


def train_epoch(model, loader, optimizer, model_name, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        inputs = get_model_input(batch, model_name, device)
        targets = batch["waypoints"].to(device)
        mask = batch["waypoints_mask"].to(device)

        optimizer.zero_grad()
        preds = model(**inputs)
        lateral_weight = 1.15 if model_name == "transformer_planner" else 1.0
        loss = masked_loss(preds, targets, mask, lateral_weight)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, model_name, device):
    model.eval()
    metric = PlannerMetric()
    total_loss = 0.0

    for batch in loader:
        inputs = get_model_input(batch, model_name, device)
        targets = batch["waypoints"].to(device)
        mask = batch["waypoints_mask"].to(device)

        preds = model(**inputs)
        loss = masked_loss(preds, targets, mask)

        total_loss += loss.item()
        metric.add(preds, targets, mask)

    return total_loss / max(len(loader), 1), metric.compute()


def train(
    model_name,
    train_dir,
    val_dir,
    num_epoch=100,
    batch_size=128,
    lr=1e-3,
    weight_decay=1e-4,
    num_workers=2,
):
    device = get_device()
    print(f"Using device: {device}")

    transform = "default" if model_name == "cnn_planner" else "state_only"

    train_loader = load_data(
        train_dir,
        transform_pipeline=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
    )

    val_loader = load_data(
        val_dir,
        transform_pipeline=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )

    model = MODEL_FACTORY[model_name]().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    best_val_metric = float("inf")

    for epoch in range(num_epoch):
        train_loss = train_epoch(
            model, train_loader, optimizer, model_name, device
        )

        val_loss, val_metrics = evaluate(
            model, val_loader, model_name, device
        )

        scheduler.step(val_metrics["l1_error"])

        print(
            f"Epoch {epoch + 1:03d}/{num_epoch} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_loss:.5f} | "
            f"Val L1: {val_metrics['l1_error']:.5f} | "
            f"Longitudinal: {val_metrics['longitudinal_error']:.5f} | "
            f"Lateral: {val_metrics['lateral_error']:.5f}"
        )

        if val_metrics["l1_error"] < best_val_metric:
            best_val_metric = val_metrics["l1_error"]
            save_path = save_model(model)
            print(f"Saved best model: {save_path}")

    print(f"Best validation L1: {best_val_metric:.5f}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_name",
        choices=list(MODEL_FACTORY.keys()),
        default="mlp_planner",
    )
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--num_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)

    args = parser.parse_args()

    train(
        model_name=args.model_name,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        num_epoch=args.num_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
