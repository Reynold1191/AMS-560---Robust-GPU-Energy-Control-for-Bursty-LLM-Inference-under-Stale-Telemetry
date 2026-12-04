# setup.ps1
# One-time environment setup for AMS 560 GPU Energy Control project.
# Run from Administrator PowerShell:  .\scripts\setup.ps1

# Work from the repository root (this script lives in scripts\).
Set-Location (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))

Write-Host "AMS 560 GPU Energy Control — Environment Setup" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan

# ── Step 1: Verify NVIDIA GPU / Driver ─────────────────────────────────────
Write-Host "`n[1] Verifying NVIDIA driver ..." -ForegroundColor Yellow
nvidia-smi
if ($LASTEXITCODE -ne 0) {
    Write-Error "nvidia-smi not found. Install NVIDIA drivers first."
    exit 1
}

# ── Step 2: Install PyTorch (CUDA 12.8, Windows, Pip, Python) ───────────────
# RTX 50-series GPUs need the CUDA 12.8 wheels. These are the tested versions.
Write-Host "`n[2] Installing PyTorch with CUDA 12.8 ..." -ForegroundColor Yellow
Write-Host "    (torch 2.11.0 | torchvision 0.26.0 | Windows | Pip | CUDA 12.8)" -ForegroundColor Gray
pip3 install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) {
    Write-Error "PyTorch install failed. Check your internet connection and CUDA version."
    exit 1
}

# ── Step 3: Install other Python dependencies ────────────────────────────────
Write-Host "`n[3] Installing other project dependencies ..." -ForegroundColor Yellow
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Error "Dependency install failed."
    exit 1
}

# ── Step 3b: Verify CUDA is accessible ───────────────────────────────────────
Write-Host "`n[3b] Verifying PyTorch CUDA ..." -ForegroundColor Yellow
python -c "import torch; ok=torch.cuda.is_available(); print('CUDA:', ok); print('GPU:', torch.cuda.get_device_name(0) if ok else 'N/A'); assert ok, 'CUDA not available'"
if ($LASTEXITCODE -ne 0) {
    Write-Error "CUDA not available after install. Ensure your NVIDIA driver supports CUDA 12.8."
    exit 1
}

# ── Step 4: Verify nvidia-smi clock control ─────────────────────────────────
Write-Host "`n[4] Testing nvidia-smi clock lock (requires Administrator) ..." -ForegroundColor Yellow
nvidia-smi -q -d SUPPORTED_CLOCKS | Select-String "Graphics" | Select-Object -First 5
$testClock = (nvidia-smi -q -d SUPPORTED_CLOCKS | Select-String "Graphics\s*:\s*(\d+)" | Select-Object -First 1) -replace ".*Graphics\s*:\s*", "" -replace "\s.*", ""
if ($testClock) {
    Write-Host "Testing clock lock to $testClock MHz ..."
    nvidia-smi -lgc "${testClock},${testClock}"
    Start-Sleep -Seconds 1
    nvidia-smi -rgc
    Write-Host "Clock control: OK" -ForegroundColor Green
} else {
    Write-Warning "Could not determine a test clock value."
}

# ── Step 5: Create results directory ────────────────────────────────────────
Write-Host "`n[5] Creating results directory ..." -ForegroundColor Yellow
New-Item -ItemType Directory -Path "results" -Force | Out-Null

# ── Step 6: Run unit tests ───────────────────────────────────────────────────
Write-Host "`n[6] Running the GPU-free tests ..." -ForegroundColor Yellow
python -m pytest -q tests

Write-Host "`n================================================" -ForegroundColor Green
Write-Host "Setup complete. Next steps:" -ForegroundColor Green
Write-Host "  1. .\scripts\run_all.ps1 -QuickTest  # fast smoke test (~50 min)"  -ForegroundColor White
Write-Host "  2. .\scripts\run_all.ps1            # full experiment matrix" -ForegroundColor White
Write-Host "  3. python src\analyze_results.py    # generate all figures" -ForegroundColor White
Write-Host "================================================" -ForegroundColor Green
