# Start a local MLflow tracking server on http://127.0.0.1:5000 (Windows PowerShell).
# Runs, models and artifacts are stored outside the repository, in $HOME\mlflow-bbc.
# Without a server, the pipeline still runs and logs to ./mlflow.db (fallback).
$store = Join-Path $HOME "mlflow-bbc"
New-Item -ItemType Directory -Force -Path $store | Out-Null
$db = ($store -replace '\\', '/') + "/mlflow.db"
$artifacts = ($store -replace '\\', '/') + "/artifacts"
$env:PYTHONUTF8 = "1"
mlflow server --host 127.0.0.1 --port 5000 `
    --backend-store-uri "sqlite:///$db" `
    --artifacts-destination "$artifacts" --serve-artifacts
