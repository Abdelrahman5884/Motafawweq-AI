# Motafawweq AI Microservice Launcher (PowerShell)
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$dRuntime = "D:\Motafawweq-ai-runtime"
if (Test-Path "$dRuntime\venv\Scripts\python.exe") {
    $pythonExe = "$dRuntime\venv\Scripts\python.exe"
    $env:HF_HOME = "$dRuntime\hf-cache"
    $env:HF_HUB_DISABLE_XET = "1"
    $env:AI_TEMP_DIR = "$dRuntime\temp"
    $env:OCR_MODEL_DIR = "$dRuntime\ocr-models"
    $env:TEMP = "$dRuntime\temp"
    $env:TMP = "$dRuntime\temp"
} elseif (Test-Path "$scriptDir\.venv\Scripts\python.exe") {
    $pythonExe = "$scriptDir\.venv\Scripts\python.exe"
} else {
    throw "Python virtual environment not found. Run setup first."
}

$aiHost = if ($env:AI_HOST) { $env:AI_HOST } else { "127.0.0.1" }
$aiPort = if ($env:AI_PORT) { $env:AI_PORT } else { "8001" }

Write-Host "Starting Motafawweq AI Service on http://${aiHost}:${aiPort} ..." -ForegroundColor Cyan
& $pythonExe -m uvicorn app.main:app --host $aiHost --port $aiPort
