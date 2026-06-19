import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from dataloader import build_dataloaders
from models import build_model
from physics import SphericalPhysicsDecoder
from utils import (
    collect_environment,
    configure_logger,
    count_parameters,
    get_device,
    get_git_commit,
    nmse_db_from_linear,
    param_error_metrics,
    save_json,
    set_seed,
    tensor_nmse,
    zero_predictor_nmse,
)


PARAM_NAMES = ["theta", "r", "tau", "beta", "phi"]


def build_parser():
    parser = argparse.ArgumentParser(description="RangeCOMPaCT static CSI-param-CSI prototype")
    parser.add_argument("--mode", choices=["decoder_check", "tiny_overfit", "train"], default="train")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--scenario", choices=["hybrid_balanced", "thz_nf_hybrid_balanced_seed42_v0.2"], default="hybrid_balanced")
    parser.add_argument("--patch-h", type=int, default=4)
    parser.add_argument("--patch-w", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lambda-h", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--run-dir", default="outputs/run")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--print-freq", type=int, default=20)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--oracle-threshold-db", type=float, default=-80.0)
    parser.add_argument("--oracle-check-samples", type=int, default=64)
    return parser


def limited_batches(loader, max_batches):
    for batch_index, batch in enumerate(loader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break
        yield batch_index, batch


def save_checkpoint(path, model, optimizer, epoch, metric, args, normalizer, h_rms, model_params):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "metric_nmse_db": metric,
            "args": vars(args),
            "normalizer": normalizer.to_dict(),
            "h_rms": h_rms,
            "model_params": model_params,
        },
        path,
    )


def load_checkpoint(path, model, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return checkpoint


@torch.no_grad()
def evaluate_true_oracle(loader, decoder, device, max_batches=None, sample_limit=None):
    nmse_sum = 0.0
    count = 0
    for _, batch in limited_batches(loader, max_batches):
        h = batch["H"].to(device=device, dtype=torch.float64)
        params = batch["params"].to(device=device, dtype=torch.float64)
        pred, clamp_stats = decoder(params, clamp=False)
        values = ((pred - h).pow(2).sum(dim=(1, 2, 3)) / h.pow(2).sum(dim=(1, 2, 3)).clamp_min(1e-12))
        if sample_limit is not None and count + values.numel() > sample_limit:
            values = values[: sample_limit - count]
        nmse_sum += values.sum().item()
        count += values.numel()
        if sample_limit is not None and count >= sample_limit:
            break
    if count == 0:
        raise RuntimeError("No oracle samples processed")
    nmse = nmse_sum / count
    return {"nmse": nmse, "nmse_db": nmse_db_from_linear(nmse), "samples": count, **clamp_stats}


def forward_losses(model, decoder, normalizer, batch, device, h_rms, lambda_h):
    h = batch["H"].to(device, non_blocking=True)
    params = batch["params"].to(device, non_blocking=True)
    h_input = h / h_rms
    params_true_norm = normalizer.normalize(params)
    params_pred_norm = model(h_input)
    params_pred = normalizer.denormalize(params_pred_norm)
    h_hat, clamp_stats = decoder(params_pred, clamp=True)
    param_loss = F.mse_loss(params_pred_norm, params_true_norm)
    h_loss = tensor_nmse(h_hat, h)
    total_loss = param_loss + lambda_h * h_loss
    return {
        "total_loss": total_loss,
        "param_loss": param_loss,
        "h_loss": h_loss,
        "h_hat": h_hat,
        "params_pred": params_pred,
        "params_true": params,
        "clamp_stats": clamp_stats,
    }


def train_one_epoch(model, decoder, normalizer, loader, device, h_rms, optimizer, args, logger):
    model.train()
    totals = {"total_loss": 0.0, "param_loss": 0.0, "h_loss": 0.0, "r_clamp_ratio": 0.0, "beta_clamp_ratio": 0.0}
    count = 0
    for batch_index, batch in limited_batches(loader, args.max_train_batches):
        losses = forward_losses(model, decoder, normalizer, batch, device, h_rms, args.lambda_h)
        optimizer.zero_grad(set_to_none=True)
        losses["total_loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        batch_size = batch["H"].shape[0]
        count += batch_size
        totals["total_loss"] += losses["total_loss"].detach().item() * batch_size
        totals["param_loss"] += losses["param_loss"].detach().item() * batch_size
        totals["h_loss"] += losses["h_loss"].detach().item() * batch_size
        totals["r_clamp_ratio"] += losses["clamp_stats"]["r_clamp_ratio"] * batch_size
        totals["beta_clamp_ratio"] += losses["clamp_stats"]["beta_clamp_ratio"] * batch_size
        if args.print_freq > 0 and batch_index % args.print_freq == 0:
            logger.info(
                "train batch=%d total=%.6e param=%.6e h_nmse_db=%.3f grad=%.6e",
                batch_index,
                totals["total_loss"] / count,
                totals["param_loss"] / count,
                nmse_db_from_linear(totals["h_loss"] / count),
                float(grad_norm),
            )
    if count == 0:
        raise RuntimeError("No training batches processed")
    return {key: value / count for key, value in totals.items()}


@torch.no_grad()
def evaluate_model(model, decoder, normalizer, loader, device, h_rms, lambda_h, max_batches=None):
    model.eval()
    totals = {"total_loss": 0.0, "param_loss": 0.0, "h_loss": 0.0, "r_clamp_ratio": 0.0, "beta_clamp_ratio": 0.0}
    count = 0
    pred_params = []
    true_params = []
    examples = []
    for _, batch in limited_batches(loader, max_batches):
        losses = forward_losses(model, decoder, normalizer, batch, device, h_rms, lambda_h)
        batch_size = batch["H"].shape[0]
        count += batch_size
        totals["total_loss"] += losses["total_loss"].item() * batch_size
        totals["param_loss"] += losses["param_loss"].item() * batch_size
        totals["h_loss"] += losses["h_loss"].item() * batch_size
        totals["r_clamp_ratio"] += losses["clamp_stats"]["r_clamp_ratio"] * batch_size
        totals["beta_clamp_ratio"] += losses["clamp_stats"]["beta_clamp_ratio"] * batch_size
        pred_cpu = losses["params_pred"].detach().cpu()
        true_cpu = losses["params_true"].detach().cpu()
        pred_params.append(pred_cpu)
        true_params.append(true_cpu)
        if len(examples) < 5:
            needed = 5 - len(examples)
            for i in range(min(needed, batch_size)):
                examples.append((true_cpu[i], pred_cpu[i]))
    if count == 0:
        raise RuntimeError("No evaluation batches processed")
    pred_all = torch.cat(pred_params, dim=0)
    true_all = torch.cat(true_params, dim=0)
    metrics = {key: value / count for key, value in totals.items()}
    metrics["h_nmse_db"] = nmse_db_from_linear(metrics["h_loss"])
    metrics.update(param_error_metrics(pred_all, true_all))
    metrics["samples"] = count
    return metrics, examples


def write_param_examples(path, examples):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        fields = ["sample", "path", *[f"true_{name}" for name in PARAM_NAMES], *[f"pred_{name}" for name in PARAM_NAMES]]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sample_index, (true_params, pred_params) in enumerate(examples):
            for path_index in range(true_params.shape[0]):
                row = {"sample": sample_index, "path": path_index}
                for idx, name in enumerate(PARAM_NAMES):
                    row[f"true_{name}"] = float(true_params[path_index, idx].item())
                    row[f"pred_{name}"] = float(pred_params[path_index, idx].item())
                writer.writerow(row)


def write_summary(path, result):
    lines = [
        "# RangeCOMPaCT Run Summary",
        "",
        f"- mode: `{result['mode']}`",
        f"- dataset: `{result['dataset']}`",
        f"- zero predictor NMSE: `{result['zero_predictor']['nmse_db']:.6f} dB`",
        f"- true-param oracle NMSE: `{result['true_param_oracle']['nmse_db']:.6f} dB`",
    ]
    if "best" in result:
        lines.extend(
            [
                f"- best epoch: `{result['best_epoch']}`",
                f"- best validation/train H NMSE: `{result['best']['h_nmse_db']:.6f} dB`",
                f"- final metric H NMSE: `{result['final_metric']['h_nmse_db']:.6f} dB`",
            ]
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    repo_dir = Path(__file__).resolve().parent
    run_dir = Path(args.run_dir)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(run_dir / "run.log")
    logger.info("command=%s", " ".join([sys.executable, *sys.argv]))

    device = get_device(args.cpu)
    logger.info("device=%s", device)
    (
        train_loader,
        val_loader,
        test_loader,
        normalizer,
        h_rms,
        dataset_dir,
        dataset_config,
    ) = build_dataloaders(
        root=args.data_root,
        scenario=args.scenario,
        batch_size=args.batch_size,
        workers=args.workers,
        pin_memory=device.type == "cuda",
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
    )
    decoder = SphericalPhysicsDecoder(dataset_config, normalizer.r_min, normalizer.r_max).to(device)
    model = build_model(args).to(device)
    model_params = count_parameters(model)
    git_commit = get_git_commit(repo_dir)

    config_payload = {
        "args": vars(args),
        "dataset": dataset_dir.name,
        "normalizer": normalizer.to_dict(),
        "h_rms": h_rms,
        "model_params": model_params,
    }
    save_json(run_dir / "config.json", config_payload)
    save_json(run_dir / "env.json", collect_environment())
    (run_dir / "git_commit.txt").write_text(git_commit + "\n", encoding="utf-8")
    (run_dir / "command.txt").write_text(" ".join([sys.executable, *sys.argv]) + "\n", encoding="utf-8")

    zero_metrics = zero_predictor_nmse(test_loader, max_batches=args.max_test_batches)
    oracle_metrics = evaluate_true_oracle(
        test_loader,
        decoder,
        device,
        max_batches=args.max_test_batches if args.mode == "decoder_check" else None,
        sample_limit=None if args.mode == "decoder_check" else args.oracle_check_samples,
    )
    logger.info("zero_nmse_db=%.6f oracle_nmse_db=%.6f", zero_metrics["nmse_db"], oracle_metrics["nmse_db"])
    if oracle_metrics["nmse_db"] > args.oracle_threshold_db:
        raise RuntimeError(
            f"True-param oracle gate failed: {oracle_metrics['nmse_db']:.3f} dB > {args.oracle_threshold_db:.3f} dB"
        )

    result = {
        "mode": args.mode,
        "dataset": dataset_dir.name,
        "git_commit": git_commit,
        "environment": collect_environment(),
        "model_params": model_params,
        "h_rms": h_rms,
        "normalizer": normalizer.to_dict(),
        "zero_predictor": zero_metrics,
        "true_param_oracle": oracle_metrics,
        "history": [],
    }

    if args.mode == "decoder_check":
        result["stop_reason"] = "decoder_check_passed"
        save_json(run_dir / "result.json", result)
        write_summary(run_dir / "summary.md", result)
        logger.info("decoder_check passed")
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_metric = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    stop_reason = "max_epochs"
    monitor_loader = train_loader if args.mode == "tiny_overfit" else val_loader
    monitor_max_batches = args.max_train_batches if args.mode == "tiny_overfit" else args.max_val_batches

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, decoder, normalizer, train_loader, device, h_rms, optimizer, args, logger)
        monitor_metrics, _ = evaluate_model(
            model,
            decoder,
            normalizer,
            monitor_loader,
            device,
            h_rms,
            args.lambda_h,
            max_batches=monitor_max_batches,
        )
        improved = monitor_metrics["h_nmse_db"] < best_metric - args.min_delta
        if improved:
            best_metric = monitor_metrics["h_nmse_db"]
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(checkpoint_dir / "best.pth", model, optimizer, epoch, best_metric, args, normalizer, h_rms, model_params)
        else:
            epochs_without_improvement += 1
        save_checkpoint(checkpoint_dir / "last.pth", model, optimizer, epoch, monitor_metrics["h_nmse_db"], args, normalizer, h_rms, model_params)
        result["history"].append({"epoch": epoch, "train": train_metrics, "monitor": monitor_metrics, "improved": improved})
        logger.info(
            "epoch=%d train_total=%.6e train_h=%.3f monitor_h=%.3f best=%.3f patience=%d/%d r_clamp=%.4f beta_clamp=%.4f",
            epoch,
            train_metrics["total_loss"],
            nmse_db_from_linear(train_metrics["h_loss"]),
            monitor_metrics["h_nmse_db"],
            best_metric,
            epochs_without_improvement,
            args.early_stopping_patience,
            monitor_metrics["r_clamp_ratio"],
            monitor_metrics["beta_clamp_ratio"],
        )
        if args.mode == "train" and epochs_without_improvement >= args.early_stopping_patience:
            stop_reason = "early_stopping"
            break

    load_checkpoint(checkpoint_dir / "best.pth", model, device)
    final_loader = train_loader if args.mode == "tiny_overfit" else test_loader
    final_max_batches = args.max_train_batches if args.mode == "tiny_overfit" else args.max_test_batches
    final_metrics, examples = evaluate_model(
        model,
        decoder,
        normalizer,
        final_loader,
        device,
        h_rms,
        args.lambda_h,
        max_batches=final_max_batches,
    )
    result.update(
        {
            "stop_reason": stop_reason,
            "best_epoch": best_epoch,
            "best": {"h_nmse_db": best_metric},
            "final_metric": final_metrics,
            "success_tiny_overfit": final_metrics["h_nmse_db"] < -10.0 if args.mode == "tiny_overfit" else None,
            "success_formal": final_metrics["h_nmse_db"] < 0.0 if args.mode == "train" else None,
        }
    )
    write_param_examples(run_dir / "param_examples.csv", examples)
    save_json(run_dir / "result.json", result)
    write_summary(run_dir / "summary.md", result)
    logger.info("finished mode=%s final_h_nmse_db=%.6f", args.mode, final_metrics["h_nmse_db"])


if __name__ == "__main__":
    main()
