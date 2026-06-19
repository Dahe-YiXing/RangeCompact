import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize RangeCOMPaCT runs")
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for result_path in sorted(runs_dir.glob("*/result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        final_metric = result.get("final_metric", {})
        rows.append(
            {
                "run_id": result_path.parent.name,
                "mode": result.get("mode"),
                "dataset": result.get("dataset"),
                "best_epoch": result.get("best_epoch"),
                "oracle_nmse_db": result.get("true_param_oracle", {}).get("nmse_db"),
                "final_h_nmse_db": final_metric.get("h_nmse_db"),
                "theta_wrapped_rmse": final_metric.get("theta_wrapped_rmse"),
                "phi_wrapped_rmse": final_metric.get("phi_wrapped_rmse"),
                "r_clamp_ratio": final_metric.get("r_clamp_ratio"),
                "beta_clamp_ratio": final_metric.get("beta_clamp_ratio"),
                "stop_reason": result.get("stop_reason"),
            }
        )
    fields = [
        "run_id",
        "mode",
        "dataset",
        "best_epoch",
        "oracle_nmse_db",
        "final_h_nmse_db",
        "theta_wrapped_rmse",
        "phi_wrapped_rmse",
        "r_clamp_ratio",
        "beta_clamp_ratio",
        "stop_reason",
    ]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| run | mode | final H NMSE/dB | oracle/dB | stop |", "|---|---|---:|---:|---|"]
    for row in rows:
        final_db = row["final_h_nmse_db"]
        oracle_db = row["oracle_nmse_db"]
        lines.append(
            f"| {row['run_id']} | {row['mode']} | "
            f"{final_db:.6f}" if isinstance(final_db, (int, float)) else f"| {row['run_id']} | {row['mode']} | NA"
        )
        if isinstance(final_db, (int, float)):
            lines[-1] += f" | {oracle_db:.6f} | {row['stop_reason']} |"
        else:
            lines[-1] += f" | {oracle_db} | {row['stop_reason']} |"
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
