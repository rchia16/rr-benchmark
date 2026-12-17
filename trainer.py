"""Fit one LOSO fold and select the checkpoint with lowest validation RR MAE."""

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from dataloader.dataset import context_loader
from evaluator import collect_predictions, forward_batch, initialize_candidate
from models import CandidateModel, CandidateOutput
from utils.metrics import metrics
from utils.reproducibility import fold_seed, mark_complete, set_seed


def candidate_settings(name: str, epochs=None) -> dict[str, float | int]:
    if name in {"imu_rr", "imu_pressure_rr", "f0"}:
        defaults = {"epochs": 20, "patience": 12, "batch_size": 16, "lr": 3e-4, "weight_decay": 1e-4}
    else:
        defaults = {"epochs": 60, "patience": 12, "batch_size": 128, "lr": 1e-3, "weight_decay": 1e-4}
    if epochs is not None:
        defaults["epochs"] = int(epochs)
    defaults["rr_weight"] = 0.1 if name in {"imu_rr", "imu_pressure_rr", "f0"} else 1.0
    defaults["pressure_weight"] = 1.0 if name in {"imu_pressure_rr", "f0"} else 0.0
    return defaults


def pressure_loss(model: CandidateModel, output: CandidateOutput, pressure: torch.Tensor) -> torch.Tensor:
    if output.pressure_stft is not None:
        target = model.network.pressure_stft_target(pressure, target_tokens=output.pressure_stft.size(1))
        return F.smooth_l1_loss(output.pressure_stft, target)
    return pressure.new_zeros(())


def train_fold(model_name, seed, subject, device, datasets, fold_dir, epochs=None):
    fold_dir.mkdir(parents=True, exist_ok=True)
    local_seed = fold_seed(seed, subject)
    set_seed(local_seed)
    settings = candidate_settings(model_name, epochs)
    train_data, validation_data, test_data = datasets
    input_channels = int(train_data.x.shape[-1])
    model = CandidateModel(model_name, input_channels)
    initialize_candidate(model, train_data, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    train_context_loader = context_loader(
        train_data, int(settings["batch_size"]), True, local_seed, 4
    )
    validation_context_loader = context_loader(
        validation_data, int(settings["batch_size"]), False, local_seed, 4
    )
    best_mae = float("inf")
    best_state = None
    wait = 0
    history = []
    for epoch in range(1, int(settings["epochs"]) + 1):
        model.train()
        train_context_loader.batch_sampler.set_epoch(epoch)
        losses = []
        for batch in train_context_loader:
            output, pressure, rr = forward_batch(model, batch, device)
            rr_loss = F.smooth_l1_loss(output.prediction.reshape(-1), rr)
            reconstruction = pressure_loss(model, output, pressure)
            loss = float(settings["rr_weight"]) * rr_loss + float(settings["pressure_weight"]) * reconstruction
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        validation_predictions, validation_targets = [], []
        with torch.no_grad():
            for batch in validation_context_loader:
                output, _pressure, rr = forward_batch(model, batch, device)
                validation_predictions.append(output.prediction.detach().cpu().reshape(-1))
                validation_targets.append(rr.detach().cpu())
        prediction = torch.cat(validation_predictions)
        target = torch.cat(validation_targets)
        validation_mae = float(torch.mean(torch.abs(prediction - target)))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_pressure_fft_MAE": validation_mae})
        if validation_mae < best_mae:
            best_mae = validation_mae
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= int(settings["patience"]):
            break
    if best_state is None:
        raise RuntimeError(f"No checkpoint was selected for {model_name}/{seed}/{subject}.")
    model.load_state_dict(best_state)
    checkpoint_path = fold_dir / "best_model.pt"
    torch.save(
        {
            "model": model_name,
            "model_state_dict": best_state,
            "input_channels": input_channels,
            "settings": settings,
            "fold_seed": local_seed,
            "selection_metric": "source_validation_pressure_fft_MAE",
            "best_validation_MAE": best_mae,
        },
        checkpoint_path,
    )
    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
    test_cache = collect_predictions(model, test_data, settings, device)
    prediction_rows = pd.DataFrame(
        {
            "model": model_name,
            "seed": seed,
            "subject": subject,
            "condition": [item.condition for item in test_cache["metadata"]],
            "run_index": [item.run_index for item in test_cache["metadata"]],
            "window_index": [item.window_index for item in test_cache["metadata"]],
            "start_time": [item.start_time for item in test_cache["metadata"]],
            "rr_true": test_cache["target"],
            "rr_pred": test_cache["prediction"],
        }
    )
    prediction_rows.to_csv(fold_dir / "predictions.csv", index=False)
    metric_row = {
        "model": model_name,
        "seed": seed,
        "subject": subject,
        "deterministic": False,
        "best_validation_MAE": best_mae,
        **metrics(test_cache["target"], test_cache["prediction"]),
    }
    pd.DataFrame([metric_row]).to_csv(fold_dir / "metrics.csv", index=False)
    mark_complete(fold_dir, ["best_model.pt", "history.csv", "predictions.csv", "metrics.csv"],
                  prediction_rows=len(prediction_rows))
