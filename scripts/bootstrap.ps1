# D_A_GeoFormer GPU-worker bootstrap (Windows PowerShell).
#
# One command, from a fresh PowerShell:
#   irm https://raw.githubusercontent.com/NotEmoliaN/D_A_GeoFormer/main/scripts/bootstrap.ps1 | iex
#
# Configure with environment variables (set them before the line above):
#   GEOFORMER_DIR              checkout location (default: $HOME\D_A_GeoFormer)
#   GEOFORMER_REPO             git URL
#   PYTHON                     python launcher (default: python)
#   GEOFORMER_TORCH_INDEX_URL  e.g. https://download.pytorch.org/whl/cu124 for a CUDA wheel
#   GEOFORMER_DB_URL           Neon/Postgres URL (written to .env when set)
#   BLOB_READ_WRITE_TOKEN      Vercel Blob token (written to .env when set)
#
# Safe to re-run: an existing checkout is updated with `git pull --ff-only`, and
# an existing .venv is reused.

$ErrorActionPreference = 'Stop'

$Dir = if ($env:GEOFORMER_DIR) { $env:GEOFORMER_DIR } else { Join-Path $HOME 'D_A_GeoFormer' }
$Repo = if ($env:GEOFORMER_REPO) { $env:GEOFORMER_REPO } else { 'https://github.com/NotEmoliaN/D_A_GeoFormer.git' }
$Python = if ($env:PYTHON) { $env:PYTHON } else { 'python' }

Write-Host "== D_A_GeoFormer worker bootstrap =="
Write-Host "checkout: $Dir"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git is required. Install Git for Windows, reopen PowerShell, and re-run."
}
if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) {
    throw "Python not found (tried '$Python'). Install Python 3.10+ and reopen PowerShell."
}

if (Test-Path (Join-Path $Dir '.git')) {
    Write-Host "Updating existing checkout..."
    git -C $Dir pull --ff-only
} elseif (Test-Path $Dir) {
    throw "$Dir exists but is not a git checkout. Move it away or set GEOFORMER_DIR."
} else {
    Write-Host "Cloning $Repo"
    git clone $Repo $Dir
}

$Venv = Join-Path $Dir '.venv'
$Py = Join-Path $Venv 'Scripts\python.exe'
if (-not (Test-Path $Py)) {
    Write-Host "Creating virtualenv at $Venv"
    & $Python -m venv $Venv
} else {
    Write-Host "Reusing existing virtualenv"
}

Write-Host "Installing Python dependencies (this can take a few minutes)..."
& $Py -m pip install --upgrade pip --quiet
if ($env:GEOFORMER_TORCH_INDEX_URL) {
    Write-Host "Installing torch from $env:GEOFORMER_TORCH_INDEX_URL"
    & $Py -m pip install torch --index-url $env:GEOFORMER_TORCH_INDEX_URL
}
& $Py -m pip install -r (Join-Path $Dir 'requirements.txt')
& $Py -m pip install -e $Dir

$InitArgs = @()
if ($env:GEOFORMER_DB_URL) { $InitArgs += @('--db-url', $env:GEOFORMER_DB_URL) }
if ($env:BLOB_READ_WRITE_TOKEN) { $InitArgs += @('--blob-token', $env:BLOB_READ_WRITE_TOKEN) }
if ($InitArgs.Count -gt 0) {
    Write-Host "Writing database/storage credentials to .env"
    & $Py -m geoformer init --non-interactive @InitArgs
} else {
    Write-Host "No GEOFORMER_DB_URL / BLOB_READ_WRITE_TOKEN set -- configure later with:"
    Write-Host "  .\geoformer.cmd init"
}

Write-Host ""
& $Py -m geoformer doctor

Write-Host ""
Write-Host "== Ready =="
Write-Host "Activate the environment:  & '$Venv\Scripts\Activate.ps1'"
Write-Host "Then, from $Dir:"
Write-Host "  .\geoformer.cmd init                  # if not configured above"
Write-Host "  .\geoformer.cmd data                  # download all 801 labeled tiles"
Write-Host "  .\geoformer.cmd up --preset gpu       # doctor -> data -> train -> samples"
Write-Host "  .\geoformer.cmd watch                 # keep processing dashboard uploads"
