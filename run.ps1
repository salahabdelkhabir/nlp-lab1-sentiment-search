#!/usr/bin/env pwsh
# Production startup script for Windows
param(
    [ValidateSet("dev","prod","train","test")]
    [string]$Mode = "dev"
)

$ErrorActionPreference = "Stop"

function Start-Dev {
    Write-Host "Starting development server..." -ForegroundColor Green
    uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
}

function Start-Prod {
    Write-Host "Starting production server..." -ForegroundColor Green
    $workers = if ($env:API_WORKERS) { $env:API_WORKERS } else { 2 }
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers $workers --loop uvloop --http httptools
}

function Start-Train {
    Write-Host "Training all models..." -ForegroundColor Green
    python -m src.pipeline preprocess
    python -m src.pipeline train_amazon
    python -m src.pipeline train_sentiment140
    Write-Host "Training complete!" -ForegroundColor Green
}

function Start-Test {
    Write-Host "Running tests..." -ForegroundColor Green
    python -m pytest tests/ -v
}

switch ($Mode) {
    "dev"   { Start-Dev }
    "prod"  { Start-Prod }
    "train" { Start-Train }
    "test"  { Start-Test }
    default { Start-Dev }
}
