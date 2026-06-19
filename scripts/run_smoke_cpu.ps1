$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = if ($env:PYTHON) { $env:PYTHON } else { "D:\Anaconda\anaconda_python_3.12\envs\RangeTransNet\python.exe" }
$DataRoot = if ($env:DATA_ROOT) { $env:DATA_ROOT } else { Join-Path (Split-Path -Parent $Root) "data_static" }

Push-Location $Root
try {
  & $Python -m py_compile main.py summarize_results.py dataloader\thz_static.py models\compact.py physics\spherical.py utils\metrics.py utils\runtime.py
  & $Python -m unittest discover -s tests -v
  & $Python main.py --mode decoder_check --data-root $DataRoot --scenario hybrid_balanced --cpu --batch-size 1 --max-test-samples 4 --run-dir outputs_smoke\decoder_check
  & $Python main.py --mode tiny_overfit --data-root $DataRoot --scenario hybrid_balanced --cpu --batch-size 1 --epochs 1 --max-train-samples 2 --max-val-samples 2 --max-test-samples 2 --max-train-batches 1 --run-dir outputs_smoke\tiny_overfit
}
finally {
  Pop-Location
}
