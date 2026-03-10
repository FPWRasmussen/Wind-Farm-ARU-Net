import random
from pathlib import Path

import h5py
import numpy as np
from py_wake.deficit_models import TurboGaussianDeficit
from py_wake.deficit_models.utils import ct2a_mom1d
from py_wake.flow_map import HorizontalGrid
from py_wake.ground_models.ground_models import Mirror
from py_wake.rotor_avg_models.gaussian_overlap_model import GaussianOverlapAvgModel
from py_wake.site._site import UniformSite
from py_wake.superposition_models import SquaredSum
from py_wake.wind_turbines import WindTurbine
from py_wake.wind_farm_models import PropagateDownwind
from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

from src.playgen import PLayGen


OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "sample.h5"
NUM_SAMPLES = 100
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
SEED = 42
X_RANGE = (0.0, 512.0)
Y_RANGE = (0.0, 256.0)
RESOLUTION = (512, 256)
FLOW_HEIGHT = 1.0
FARM_CENTER = (64.0, 128.0)
SPACING_RANGE = (3.0, 10.0)
WIND_SPEED_RANGE = (4.0, 25.0)
TURBULENCE_RANGE = (0.03, 0.25)
WIND_DIRECTION = 270.0


class SimpleDTU10MW(WindTurbine):
    def __init__(self):
        super().__init__(
            name="wt",
            diameter=1,
            hub_height=1,
            powerCtFunction=PowerCtTabular(
                ws=[3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
                power=[0.0, 204.5, 663.3, 1333.4, 2305.6, 3469.6, 4993.1, 6885.7, 9164.9, 10139.1, 10148.0, 10139.3, 10181.6, 10141.8, 10139.9, 10139.8, 10152.1, 10145.8, 10143.7, 10141.1, 10139.4, 10143.4, 10135.8],
                power_unit="kw",
                ct=[0.0, 0.923, 0.919, 0.904, 0.858, 0.814, 0.814, 0.814, 0.814, 0.577, 0.419, 0.323, 0.259, 0.211, 0.175, 0.148, 0.126, 0.109, 0.095, 0.084, 0.074, 0.066, 0.059],
                method="linear",
            ),
        )


def adjust_layout(points):
    points = points.copy()
    max_x = np.max(points[:, 0])
    center_y = (np.max(points[:, 1]) + np.min(points[:, 1])) / 2
    x_offset = -max_x + FARM_CENTER[0]
    y_offset = -center_y + FARM_CENTER[1]
    points[:, 0] += x_offset
    points[:, 1] += y_offset
    return points


def layout_fits_domain(points):
    dx = (X_RANGE[1] - X_RANGE[0]) / max(1, RESOLUTION[0] - 1)
    dy = (Y_RANGE[1] - Y_RANGE[0]) / max(1, RESOLUTION[1] - 1)
    margin = max(dx, dy)
    return (
        np.min(points[:, 0]) >= X_RANGE[0] + margin
        and np.max(points[:, 0]) <= X_RANGE[1] - margin
        and np.min(points[:, 1]) >= Y_RANGE[0] + margin
        and np.max(points[:, 1]) <= Y_RANGE[1] - margin
    )


def generate_playgen_layout():
    for _ in range(100):
        spacing = np.random.uniform(*SPACING_RANGE)
        generator = PLayGen(D=1.0, spacing=spacing, spacing_units="D")
        points = adjust_layout(generator().astype(np.float32))
        if len(points) > 0 and layout_fits_domain(points):
            return points
    raise RuntimeError("Could not generate a valid layout")


def position_to_grid(positions):
    x_coords = np.linspace(X_RANGE[0], X_RANGE[1], RESOLUTION[0])
    y_coords = np.linspace(Y_RANGE[0], Y_RANGE[1], RESOLUTION[1])
    grid = np.zeros((RESOLUTION[1], RESOLUTION[0]), dtype=np.float32)
    for x, y in positions.reshape(-1, 2):
        x_idx = np.argmin(np.abs(x_coords - x))
        y_idx = np.argmin(np.abs(y_coords - y))
        if not (0 < x_idx < len(x_coords) - 1) or not (0 < y_idx < len(y_coords) - 1):
            raise ValueError("Layout exceeds grid domain")
        x_dist = x - x_coords[x_idx]
        y_dist = y - y_coords[y_idx]
        x_con = 1 - np.abs(x_dist) / (x_coords[1] - x_coords[0])
        y_con = 1 - np.abs(y_dist) / (y_coords[1] - y_coords[0])
        if x_dist >= 0 and y_dist >= 0:
            grid[y_idx, x_idx] += x_con * y_con
            grid[y_idx, x_idx + 1] += (1 - x_con) * y_con
            grid[y_idx + 1, x_idx] += x_con * (1 - y_con)
            grid[y_idx + 1, x_idx + 1] += (1 - x_con) * (1 - y_con)
        elif x_dist >= 0 and y_dist < 0:
            grid[y_idx, x_idx] += x_con * y_con
            grid[y_idx, x_idx + 1] += (1 - x_con) * y_con
            grid[y_idx - 1, x_idx] += x_con * (1 - y_con)
            grid[y_idx - 1, x_idx + 1] += (1 - x_con) * (1 - y_con)
        elif x_dist < 0 and y_dist >= 0:
            grid[y_idx, x_idx] += x_con * y_con
            grid[y_idx, x_idx - 1] += (1 - x_con) * y_con
            grid[y_idx + 1, x_idx] += x_con * (1 - y_con)
            grid[y_idx + 1, x_idx - 1] += (1 - x_con) * (1 - y_con)
        else:
            grid[y_idx, x_idx] += x_con * y_con
            grid[y_idx, x_idx - 1] += (1 - x_con) * y_con
            grid[y_idx - 1, x_idx] += x_con * (1 - y_con)
            grid[y_idx - 1, x_idx - 1] += (1 - x_con) * (1 - y_con)
    return grid, x_coords, y_coords


def run_pywake_simulation(positions, wind_speed, turbulence_intensity):
    site = UniformSite()
    turbine = SimpleDTU10MW()
    wake_deficit = TurboGaussianDeficit(
        ct2a=ct2a_mom1d,
        groundModel=Mirror(SquaredSum()),
        rotorAvgModel=GaussianOverlapAvgModel(),
        ctlim=0.96,
    )
    wake_deficit.WS_key = "WS_jlk"
    model = PropagateDownwind(
        site,
        turbine,
        wake_deficitModel=wake_deficit,
        superpositionModel=SquaredSum(),
        turbulenceModel=None,
    )
    simulation = model(*positions.T, wd=WIND_DIRECTION, ws=wind_speed, TI=turbulence_intensity)
    flow_map = simulation.flow_map(
        HorizontalGrid(
            x=np.linspace(X_RANGE[0], X_RANGE[1], RESOLUTION[0]),
            y=np.linspace(Y_RANGE[0], Y_RANGE[1], RESOLUTION[1]),
            h=FLOW_HEIGHT,
        )
    )
    return np.asarray(flow_map.WS_eff.squeeze(), dtype=np.float32)


def get_split(index):
    train_count = max(1, int(NUM_SAMPLES * TRAIN_RATIO))
    val_count = max(1, int(NUM_SAMPLES * VAL_RATIO)) if NUM_SAMPLES >= 3 else 0
    if train_count + val_count >= NUM_SAMPLES:
        train_count = max(1, NUM_SAMPLES - 2)
        val_count = 1
    train_end = train_count
    val_end = train_count + val_count
    if index < train_end:
        return "train"
    if index < val_end:
        return "val"
    return "test"


def write_h5(split_data):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        OUTPUT_PATH.unlink()
    with h5py.File(OUTPUT_PATH, "w") as handle:
        handle.attrs["x_range"] = X_RANGE
        handle.attrs["y_range"] = Y_RANGE
        handle.attrs["resolution"] = RESOLUTION
        handle.attrs["label_names"] = ["wind_speed", "turbulence_intensity"]
        for split, values in split_data.items():
            group = handle.create_group(split)
            grids = np.stack(values["grid"]).astype(np.float32)
            outputs = np.stack(values["output"]).astype(np.float32)
            labels = np.stack(values["labels"]).astype(np.float32)
            sample_ids = np.asarray(values["sample_id"], dtype=np.int64)
            group.create_dataset("grid", data=grids, compression="gzip")
            group.create_dataset("output", data=outputs, compression="gzip")
            group.create_dataset("labels", data=labels, compression="gzip")
            group.create_dataset("sample_id", data=sample_ids, compression="gzip")


def generate_dataset():
    random.seed(SEED)
    np.random.seed(SEED)
    split_data = {
        "train": {"grid": [], "output": [], "labels": [], "sample_id": []},
        "val": {"grid": [], "output": [], "labels": [], "sample_id": []},
        "test": {"grid": [], "output": [], "labels": [], "sample_id": []},
    }
    for index in range(NUM_SAMPLES):
        split = get_split(index)
        positions = generate_playgen_layout()
        wind_speed = np.random.uniform(*WIND_SPEED_RANGE)
        turbulence_intensity = np.random.uniform(*TURBULENCE_RANGE)
        grid, _, _ = position_to_grid(positions)
        flow_map = run_pywake_simulation(positions, wind_speed, turbulence_intensity)
        split_data[split]["grid"].append(grid.astype(np.float32))
        split_data[split]["output"].append(flow_map.astype(np.float32))
        split_data[split]["labels"].append(np.array([wind_speed, turbulence_intensity], dtype=np.float32))
        split_data[split]["sample_id"].append(index)
        print(f"generated {index + 1}/{NUM_SAMPLES} split={split} turbines={len(positions)}")
    write_h5(split_data)
    print(f"saved={OUTPUT_PATH}")


if __name__ == "__main__":
    generate_dataset()
