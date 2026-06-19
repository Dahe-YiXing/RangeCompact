# RangeCOMPaCT

COMPaCT-inspired static parametric CSI feedback prototype for the THz v0.2
dataset.

This is not a reproduction of temporal COMPaCT. The v0.2 dataset has no UE
trajectory, so this project treats the task as the static `w=1` special case:

```text
H [B,2,64,256] -> Transformer encoder -> params_pred [B,3,5]
  -> spherical physics decoder -> H_hat [B,2,64,256]
```

The first version supports only `hybrid_balanced`.

## Data Contract

Each batch contains:

```text
batch["H"]      [B,2,64,256]
batch["params"] [B,3,5] = [theta, r, tau, beta, phi]
```

The v0.2 supervision assumes a fixed path order: path 0 is LoS and paths 1-2
are NLoS paths sorted by the dataset generator rule. This version directly
supervises `[B,3,5]`; it does not solve permutation-invariant path matching.

## Gates

Run these in order:

```powershell
scripts\run_smoke_cpu.ps1
```

On AutoDL:

```bash
bash scripts/autodl_prepare.sh
bash scripts/run_smoke_test.sh
bash scripts/run_tiny_overfit.sh
SCENARIO=hybrid_balanced EPOCHS=50 bash scripts/run_one_experiment.sh
```

Training is gated by:

- true-param oracle NMSE <= -80 dB
- tiny overfit train H NMSE < -10 dB before formal training

## Metrics

Runs report zero predictor NMSE, true-param oracle NMSE, predicted-param H NMSE,
ordinary parameter RMSE, wrapped angle RMSE for `theta` and `phi`, and clamp
ratios for `r` and `beta`.
