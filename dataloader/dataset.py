"""Memory-mapped benchmark signals and same-run temporal context."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

KEYS = ["subject", "condition", "run_index", "window_index"]


def load_domain(data_dir, domain):
    directory = data_dir / "processed" / domain
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected {directory}. Extract the benchmark data archive first.")
    windows = pd.read_csv(directory / "windows.csv")
    imu = np.load(directory / "imu.npy", mmap_mode="r")
    pressure = np.load(directory / "pressure.npy", mmap_mode="r")
    if imu.shape != (len(windows), 2400, 6) or pressure.shape != (len(windows), 360):
        raise ValueError(f"Incorrect signal shapes in {directory}")
    if windows.duplicated(KEYS).any() or not np.isfinite(windows.corrected_rr).all():
        raise ValueError(f"Duplicate windows or invalid references in {directory}")
    return windows, imu, pressure


@dataclass(frozen=True)
class WindowMetadata:
    subject: str
    window_index: int
    condition: str = ""
    run_index: int = 0
    start_time: float | None = None
    end_time: float | None = None


class WindowDataset(Dataset):
    """Tensor windows with metadata retained on the dataset, not hidden in batches."""

    def __init__(self, x: np.ndarray, pressure: np.ndarray, conditions: np.ndarray, rr: np.ndarray, metadata: Sequence[WindowMetadata]):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.pressure = torch.as_tensor(pressure, dtype=torch.float32)
        self.conditions = torch.as_tensor(conditions, dtype=torch.float32)
        self.rr = torch.as_tensor(rr, dtype=torch.float32)
        self.metadata = tuple(metadata)
        if len(self.x) != len(self.metadata):
            raise ValueError("Window tensors and metadata must have the same length.")

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        # x remains (time, channels), the layout expected by TinyIMU2PressureViT.
        return self.x[index], self.pressure[index], self.conditions[index], self.rr[index]


def contiguous_run_slices(metadata: Sequence[WindowMetadata]) -> list[tuple[int, int]]:
    """Return slices that never cross a subject, condition, or recording run."""
    if not metadata:
        return []
    slices = []
    start = 0
    for end in range(1, len(metadata) + 1):
        if end == len(metadata) or (
            metadata[end].subject, metadata[end].condition, metadata[end].run_index
        ) != (
            metadata[start].subject, metadata[start].condition, metadata[start].run_index
        ):
            slices.append((start, end))
            start = end
    return slices


class HomogeneousRunBatchSampler(Sampler[list[int]]):
    """Shuffle complete batches while preserving time order and run membership."""

    def __init__(self, dataset: WindowDataset, batch_size: int, *, shuffle_batches: bool, seed: int):
        self.shuffle_batches = bool(shuffle_batches)
        self.seed = int(seed)
        self.epoch = 0
        self.batches = []
        for start, end in contiguous_run_slices(dataset.metadata):
            for batch_start in range(start, end, int(batch_size)):
                self.batches.append(list(range(batch_start, min(batch_start + int(batch_size), end))))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        order = np.arange(len(self.batches))
        if self.shuffle_batches:
            np.random.default_rng(self.seed + self.epoch).shuffle(order)
        for index in order:
            yield self.batches[int(index)]

    def __len__(self) -> int:
        return len(self.batches)


class ContextDataset(Dataset):
    """Attach the current and three preceding same-run windows."""

    def __init__(self, base: WindowDataset, context_windows: int = 4):
        self.base = base
        self.x = base.x
        self.pressure = base.pressure
        self.conditions = base.conditions
        self.rr = base.rr
        self.metadata = base.metadata
        self.context_windows = int(context_windows)
        self.run_starts: list[int] = []
        run_start = 0
        for index, metadata in enumerate(self.metadata):
            if index and (
                metadata.subject,
                metadata.condition,
                metadata.run_index,
            ) != (
                self.metadata[index - 1].subject,
                self.metadata[index - 1].condition,
                self.metadata[index - 1].run_index,
            ):
                run_start = index
            self.run_starts.append(run_start)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        start = max(self.run_starts[index], index - self.context_windows + 1)
        history = self.x[start : index + 1]
        context = torch.zeros((self.context_windows, *self.x.shape[1:]), dtype=self.x.dtype)
        mask = torch.zeros(self.context_windows, dtype=torch.bool)
        context[-len(history) :] = history
        mask[-len(history) :] = True
        return (
            self.x[index],
            self.pressure[index],
            self.conditions[index],
            self.rr[index],
            context,
            mask,
        )


def context_loader(base: WindowDataset, batch_size: int, shuffle: bool, seed: int, context_windows: int) -> DataLoader:
    dataset = ContextDataset(base, context_windows=context_windows)
    sampler = HomogeneousRunBatchSampler(
        dataset, batch_size=int(batch_size), shuffle_batches=bool(shuffle), seed=int(seed)
    )
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0)


def metadata(rows):
    return tuple(WindowMetadata(r.subject, r.window_index, r.condition, r.run_index,
                                r.reference_start, r.reference_end) for r in rows.itertuples())


def subset(data, rows):
    _, imu, pressure = data
    ids = rows.index.to_numpy()
    return WindowDataset(imu[ids].astype(np.float32), pressure[ids],
                         rows.condition.eq("R").to_numpy(dtype=np.float32),
                         rows.corrected_rr.to_numpy(dtype=np.float32, copy=True), metadata(rows))


def fold_datasets(data, subject):
    """Keep all other participants as sources even for a single requested test fold."""
    windows = data[0]
    source = windows.subject.ne(subject)
    train = subset(data, windows[source & windows.source_role.eq("train")])
    validation = subset(data, windows[source & windows.source_role.eq("validation")])
    test = subset(data, windows[~source])
    if not train or not validation or not test:
        raise ValueError(f"Empty partition in fold {subject}")
    return train, validation, test
