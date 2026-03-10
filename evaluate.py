from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import Normalize, WindFarmDataset
from src.model import ARUNet


DATA_PATH = Path(__file__).resolve().parent / "data" / "sample.h5"
CHECKPOINT_PATH = Path(__file__).resolve().parent / "weights" / "turbopark_best_model.pth"
RESULTS_DIR = Path(__file__).resolve().parent / "outputs" / "evaluation"
SPLIT = "test"
LABEL_RANGES = {
    "wind_speed": (4.0, 25.0),
    "turbulence_intensity": (0.03, 0.25),
}
OUTPUT_NORM_TYPE = "log_normalize"
OUTPUT_NORM_KWARGS = {"epsilon": 1e-5, "relative_max": 1.0}
MAX_SAMPLES = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_PREDICTIONS = False
SAVE_VISUALIZATIONS = True


def clear_directory(path):
    if not path.exists():
        return
    for item in path.iterdir():
        if item.is_file():
            item.unlink()


def load_plot_metadata():
    with h5py.File(DATA_PATH, "r") as handle:
        x_range = tuple(float(value) for value in handle.attrs["x_range"])
        y_range = tuple(float(value) for value in handle.attrs["y_range"])
    return x_range, y_range


def denormalize_output(normalized_output, raw_labels):
    if OUTPUT_NORM_TYPE.lower() == "rel_norm":
        ambient_ws = raw_labels[:, 0].view(-1, 1, 1, 1).to(normalized_output.device)
        return ambient_ws * (1 - normalized_output)
    if OUTPUT_NORM_TYPE.lower() == "log_normalize":
        ambient_ws = raw_labels[:, 0].view(-1, 1, 1, 1).to(normalized_output.device)
        return Normalize.inverse_log_normalize(
            normalized_output,
            ambient_ws,
            epsilon=OUTPUT_NORM_KWARGS.get("epsilon", 1e-5),
            relative_max=OUTPUT_NORM_KWARGS.get("relative_max", 1.0),
        )
    if OUTPUT_NORM_TYPE.lower() == "min_max":
        min_val = OUTPUT_NORM_KWARGS.get("min", LABEL_RANGES["wind_speed"][0])
        max_val = OUTPUT_NORM_KWARGS.get("max", LABEL_RANGES["wind_speed"][1])
        return normalized_output * (max_val - min_val) + min_val
    raise ValueError(f"Unsupported output normalization: {OUTPUT_NORM_TYPE}")


def plot_comparison(flow_true, flow_pred, save_path, x_range, y_range):
    flow_true = np.asarray(flow_true)
    flow_pred = np.asarray(flow_pred)
    diff = flow_pred - flow_true
    combined = np.concatenate([flow_true.ravel(), flow_pred.ravel()])
    vmin = np.percentile(combined, 2)
    vmax = np.percentile(combined, 98)
    diff_abs = np.percentile(np.abs(diff), 98)
    extent = [x_range[0], x_range[1], y_range[0], y_range[1]]
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True, sharey=True)
    im0 = axes[0].imshow(flow_true, cmap="jet_r", vmin=vmin, vmax=vmax, origin="lower", extent=extent, aspect="equal")
    im1 = axes[1].imshow(flow_pred, cmap="jet_r", vmin=vmin, vmax=vmax, origin="lower", extent=extent, aspect="equal")
    im2 = axes[2].imshow(diff, cmap="coolwarm", vmin=-diff_abs, vmax=diff_abs, origin="lower", extent=extent, aspect="equal")
    axes[0].set_title("Ground Truth")
    axes[1].set_title("Prediction")
    axes[2].set_title("Prediction Error")
    for ax in axes:
        ax.set_ylabel("y/D")
    axes[2].set_xlabel("x/D")
    cbar0 = plt.colorbar(im0, ax=axes[0])
    cbar1 = plt.colorbar(im1, ax=axes[1])
    cbar2 = plt.colorbar(im2, ax=axes[2])
    cbar0.set_label("Wind speed [m/s]")
    cbar1.set_label("Wind speed [m/s]")
    cbar2.set_label("Error [m/s]")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(flow_true, flow_pred, save_path):
    flow_true = np.asarray(flow_true).ravel()
    flow_pred = np.asarray(flow_pred).ravel()
    diff = flow_pred - flow_true
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    denom = np.sum((flow_true - np.mean(flow_true)) ** 2)
    r2 = 1 - np.sum(diff ** 2) / denom if denom > 0 else 0.0
    max_val = max(float(flow_true.max()), float(flow_pred.max()))
    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(flow_true, flow_pred, s=2, c=np.abs(diff), cmap="jet", alpha=0.5)
    ax.plot([0, max_val], [0, max_val], "k--", linewidth=1.5)
    ax.set_xlabel("Ground truth wind speed [m/s]")
    ax.set_ylabel("Predicted wind speed [m/s]")
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_aspect("equal")
    ax.text(
        0.05,
        0.95,
        f"MAE = {mae:.4f}\nRMSE = {rmse:.4f}\nR2 = {r2:.4f}",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("|Error| [m/s]")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_dataloader():
    transform = Normalize("min_max", OUTPUT_NORM_TYPE, LABEL_RANGES, OUTPUT_NORM_KWARGS)
    dataset = WindFarmDataset(
        dataset_path=DATA_PATH,
        split=SPLIT,
        transform=transform,
        label_ranges=LABEL_RANGES,
        output_norm_kwargs=OUTPUT_NORM_KWARGS,
        max_samples=MAX_SAMPLES,
    )
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if SAVE_PREDICTIONS:
        predictions_dir = RESULTS_DIR / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        clear_directory(predictions_dir)
    if SAVE_VISUALIZATIONS:
        visualizations_dir = RESULTS_DIR / "visualizations"
        visualizations_dir.mkdir(parents=True, exist_ok=True)
        clear_directory(visualizations_dir)
    model = ARUNet().to(DEVICE)
    state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    dataloader = make_dataloader()
    x_range, y_range = load_plot_metadata()
    mae = nn.L1Loss()
    mse = nn.MSELoss()
    normalized_maes = []
    normalized_mses = []
    physical_maes = []
    physical_mses = []
    all_true = []
    all_pred = []
    with torch.inference_mode():
        for batch in dataloader:
            grid = batch["grid"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            output = batch["output"].to(DEVICE)
            raw_output = batch["raw_output"].to(DEVICE)
            raw_labels = batch["raw_labels"].to(DEVICE)
            sample_id = int(batch["sample_id"].item())
            prediction = model(grid, labels)
            prediction_denorm = denormalize_output(prediction, raw_labels)
            normalized_maes.append(mae(prediction, output).item())
            normalized_mses.append(mse(prediction, output).item())
            physical_maes.append(mae(prediction_denorm, raw_output).item())
            physical_mses.append(mse(prediction_denorm, raw_output).item())
            true_np = raw_output.squeeze().cpu().numpy()
            pred_np = prediction_denorm.squeeze().cpu().numpy()
            all_true.append(true_np)
            all_pred.append(pred_np)
            if SAVE_PREDICTIONS:
                np.save(RESULTS_DIR / "predictions" / f"sample_{sample_id:04d}.npy", pred_np)
            if SAVE_VISUALIZATIONS:
                plot_comparison(
                    true_np,
                    pred_np,
                    RESULTS_DIR / "visualizations" / f"comparison_{sample_id:04d}.png",
                    x_range,
                    y_range,
                )
    if SAVE_VISUALIZATIONS and all_true:
        plot_scatter(np.stack(all_true), np.stack(all_pred), RESULTS_DIR / "visualizations" / "scatter.png")
    print(f"normalized_mae={np.mean(normalized_maes):.6f}")
    print(f"normalized_mse={np.mean(normalized_mses):.6f}")
    print(f"normalized_rmse={np.sqrt(np.mean(normalized_mses)):.6f}")
    print(f"physical_mae={np.mean(physical_maes):.6f}")
    print(f"physical_mse={np.mean(physical_mses):.6f}")
    print(f"physical_rmse={np.sqrt(np.mean(physical_mses)):.6f}")


if __name__ == "__main__":
    main()
