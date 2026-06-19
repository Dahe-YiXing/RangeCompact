import math

import torch


def sample_nmse(prediction, target, eps=1e-12):
    dims = tuple(range(1, target.ndim))
    error_power = (prediction - target).pow(2).sum(dim=dims)
    target_power = target.pow(2).sum(dim=dims).clamp_min(eps)
    return error_power / target_power


def tensor_nmse(prediction, target):
    return sample_nmse(prediction, target).mean()


def nmse_db_from_linear(nmse, eps=1e-12):
    return 10.0 * math.log10(max(float(nmse), eps))


def zero_predictor_nmse(loader, max_batches=None):
    total = 0.0
    count = 0
    for batch_idx, batch in enumerate(loader, start=1):
        if max_batches is not None and batch_idx > max_batches:
            break
        h = batch["H"]
        values = sample_nmse(torch.zeros_like(h), h)
        total += values.sum().item()
        count += values.numel()
    if count == 0:
        raise RuntimeError("No samples for zero predictor evaluation")
    nmse = total / count
    return {"nmse": nmse, "nmse_db": nmse_db_from_linear(nmse)}


def wrapped_angle_diff(pred, target):
    return torch.atan2(torch.sin(pred - target), torch.cos(pred - target))


@torch.no_grad()
def param_error_metrics(pred, target):
    diff = pred - target
    rmse = torch.sqrt(diff.pow(2).mean(dim=(0, 1)))
    theta_wrapped = torch.sqrt(wrapped_angle_diff(pred[:, :, 0], target[:, :, 0]).pow(2).mean())
    phi_wrapped = torch.sqrt(wrapped_angle_diff(pred[:, :, 4], target[:, :, 4]).pow(2).mean())
    return {
        "theta_rmse": float(rmse[0].item()),
        "r_rmse_meter": float(rmse[1].item()),
        "tau_rmse_second": float(rmse[2].item()),
        "beta_rmse": float(rmse[3].item()),
        "phi_rmse": float(rmse[4].item()),
        "theta_wrapped_rmse": float(theta_wrapped.item()),
        "phi_wrapped_rmse": float(phi_wrapped.item()),
    }
