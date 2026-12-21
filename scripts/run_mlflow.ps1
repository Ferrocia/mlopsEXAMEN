param(
    [int]$Port = 5005,
    [string]$HostAddr = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

$mlflow = Join-Path ".venv" "Scripts\mlflow.exe"
if (-not (Test-Path $mlflow)) {
    throw "mlflow.exe не найден: $mlflow. Сначала выполните: uv sync"
}

$process = Start-Process -FilePath $mlflow `
    -ArgumentList "server",
        "--backend-store-uri", "sqlite:///mlflow.db",
        "--artifacts-destination", "./mlartifacts",
        "--host", $HostAddr,
        "--port", $Port `
    -PassThru -NoNewWindow `
    -RedirectStandardOutput "mlflow.log" `
    -RedirectStandardError "mlflow_err.log"

$process.Id | Out-File -FilePath ".mlflow.pid" -Encoding ascii
Write-Host "MLflow PID: $($process.Id)"
Write-Host "URL: http://${HostAddr}:${Port}"
