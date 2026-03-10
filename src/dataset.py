from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class Normalize:
    def __init__(self, label_norm_type, output_norm_type, label_ranges, output_norm_kwargs=None):
        self.label_norm_type = label_norm_type
        self.output_norm_type = output_norm_type
        self.label_ranges = label_ranges
        self.output_norm_kwargs = output_norm_kwargs or {}

    def __call__(self, sample):
        labels = sample["labels"]
        output = sample["output"]
        raw_labels = sample["raw_labels"]
        if self.label_norm_type.lower() == "min_max":
            labels = self._label_min_max_normalize(labels)
        if self.output_norm_type.lower() == "rel_norm":
            output = self._output_relative_normalize(output)
        elif self.output_norm_type.lower() == "min_max":
            output = self._output_min_max_normalize(output)
        elif self.output_norm_type.lower() == "log_normalize":
            output = self._output_log_normalize(output, raw_labels)
        sample["labels"] = labels
        sample["output"] = output
        return sample

    def _label_min_max_normalize(self, labels):
        mins = torch.tensor(
            [
                self.label_ranges["wind_speed"][0],
                self.label_ranges["turbulence_intensity"][0],
            ],
            dtype=labels.dtype,
        )
        maxs = torch.tensor(
            [
                self.label_ranges["wind_speed"][1],
                self.label_ranges["turbulence_intensity"][1],
            ],
            dtype=labels.dtype,
        )
        denom = torch.clamp(maxs - mins, min=1e-8)
        return (labels - mins) / denom

    def _output_relative_normalize(self, output):
        max_vals = output.amax(dim=(1, 2), keepdim=True)
        max_vals = torch.where(max_vals == 0, torch.full_like(max_vals, 1e-8), max_vals)
        return 1 - output / max_vals

    def _output_min_max_normalize(self, output):
        min_val = self.output_norm_kwargs.get("min", self.label_ranges["wind_speed"][0])
        max_val = self.output_norm_kwargs.get("max", self.label_ranges["wind_speed"][1])
        min_tensor = torch.as_tensor(min_val, dtype=output.dtype, device=output.device)
        max_tensor = torch.as_tensor(max_val, dtype=output.dtype, device=output.device)
        denom = torch.clamp(max_tensor - min_tensor, min=1e-8)
        normalized = (output - min_tensor) / denom
        return torch.clamp(normalized, 0.0, 1.0)

    def _output_log_normalize(self, output, labels):
        epsilon = self.output_norm_kwargs.get("epsilon", 1e-5)
        relative_max = self.output_norm_kwargs.get("relative_max", 1.0)
        ambient_ws = labels[0].to(dtype=output.dtype, device=output.device)
        ambient_ws = torch.where(
            ambient_ws <= 0,
            torch.tensor(epsilon, dtype=ambient_ws.dtype, device=ambient_ws.device),
            ambient_ws,
        )
        output = torch.minimum(output, ambient_ws)
        relative = 1 - output / ambient_ws
        log_min = np.log(epsilon)
        log_max = np.log(relative_max)
        relative_clamped = torch.clamp(relative, min=epsilon, max=relative_max)
        log_values = torch.log(relative_clamped)
        normalized = (log_values - log_min) / (log_max - log_min)
        return torch.clamp(normalized, 0.0, 1.0)

    @staticmethod
    def inverse_log_normalize(normalized, ambient_ws, epsilon=1e-5, relative_max=1.0):
        ambient_ws = ambient_ws.to(dtype=normalized.dtype, device=normalized.device)
        ambient_ws = torch.where(
            ambient_ws <= 0,
            torch.tensor(epsilon, dtype=ambient_ws.dtype, device=ambient_ws.device),
            ambient_ws,
        )
        log_min = np.log(epsilon)
        log_max = np.log(relative_max)
        log_values = normalized * (log_max - log_min) + log_min
        relative = torch.exp(log_values)
        flow = ambient_ws * (1 - relative)
        return torch.minimum(flow, ambient_ws)


class WindFarmDataset(Dataset):
    def __init__(self, dataset_path, split, transform=None, label_ranges=None, output_norm_kwargs=None, max_samples=None):
        self.dataset_path = Path(dataset_path)
        self.split = split
        self.transform = transform
        self.label_ranges = label_ranges or {
            "wind_speed": (4.0, 25.0),
            "turbulence_intensity": (0.03, 0.25),
        }
        self.output_norm_kwargs = output_norm_kwargs or {}
        with h5py.File(self.dataset_path, "r") as handle:
            group = handle[self.split]
            self.grids = group["grid"][:].astype(np.float32)
            self.outputs = group["output"][:].astype(np.float32)
            self.labels = group["labels"][:].astype(np.float32)
            self.sample_ids = group["sample_id"][:].astype(np.int64)
        if max_samples is not None:
            max_samples = int(max_samples)
            self.grids = self.grids[:max_samples]
            self.outputs = self.outputs[:max_samples]
            self.labels = self.labels[:max_samples]
            self.sample_ids = self.sample_ids[:max_samples]

    def __len__(self):
        return len(self.grids)

    def __getitem__(self, idx):
        grid_tensor = torch.from_numpy(self.grids[idx]).unsqueeze(0)
        output_tensor = torch.from_numpy(self.outputs[idx]).unsqueeze(0)
        labels_tensor = torch.from_numpy(self.labels[idx].copy())
        sample = {
            "grid": grid_tensor,
            "output": output_tensor,
            "labels": labels_tensor,
            "raw_output": output_tensor.clone(),
            "raw_labels": labels_tensor.clone(),
            "sample_id": int(self.sample_ids[idx]),
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
