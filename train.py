from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import Normalize, WindFarmDataset
from src.model import ARUNet


DATA_PATH = Path(__file__).resolve().parent / "data" / "sample.h5"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "weights"
TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
LABEL_RANGES = {
    "wind_speed": (4.0, 25.0),
    "turbulence_intensity": (0.03, 0.25),
}
OUTPUT_NORM_TYPE = "log_normalize"
OUTPUT_NORM_KWARGS = {"epsilon": 1e-5, "relative_max": 1.0}
BATCH_SIZE = 8
NUM_WORKERS = 0
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = None
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 1.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        grid = batch["grid"].to(device)
        output = batch["output"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(grid, labels)
        loss = criterion(prediction, output)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(dataloader), 1)


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_mse = 0.0
    mae = nn.L1Loss()
    mse = nn.MSELoss()
    with torch.inference_mode():
        for batch in dataloader:
            grid = batch["grid"].to(device)
            output = batch["output"].to(device)
            labels = batch["labels"].to(device)
            prediction = model(grid, labels)
            total_loss += criterion(prediction, output).item()
            total_mae += mae(prediction, output).item()
            total_mse += mse(prediction, output).item()
    count = max(len(dataloader), 1)
    return total_loss / count, total_mae / count, total_mse / count


def make_dataloader(split, max_samples):
    transform = Normalize("min_max", OUTPUT_NORM_TYPE, LABEL_RANGES, OUTPUT_NORM_KWARGS)
    dataset = WindFarmDataset(
        dataset_path=DATA_PATH,
        split=split,
        transform=transform,
        label_ranges=LABEL_RANGES,
        output_norm_kwargs=OUTPUT_NORM_KWARGS,
        max_samples=max_samples,
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=split == TRAIN_SPLIT,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


def main():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    train_loader = make_dataloader(TRAIN_SPLIT, MAX_TRAIN_SAMPLES)
    val_loader = make_dataloader(VAL_SPLIT, MAX_VAL_SAMPLES)
    model = ARUNet().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    best_val_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_mae, val_mse = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_model.pth")
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f} "
            f"val_mae={val_mae:.6f} "
            f"val_mse={val_mse:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )


if __name__ == "__main__":
    main()
