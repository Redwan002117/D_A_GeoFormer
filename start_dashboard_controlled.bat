@echo off
REM ============================================================================
REM D_A_GeoFormer - Complete Dashboard-Controlled Setup
REM ============================================================================
REM This script sets up everything needed to control training from the dashboard:
REM   1. Starts Cloudflare Tunnel (stable webhook URL)
REM   2. Starts the geoformer local worker
REM   3. Provides Vercel env var instructions
REM ============================================================================

echo ============================================================================
echo  D_A_GeoFormer Dashboard-Controlled Training Setup
echo ============================================================================
echo.

REM Check if .venv312 exists
if not exist "D:\Thesis\D_A_GeoFormer\.venv312\Scripts\python.exe" (
    echo ERROR: .venv312 not found. Please run setup first.
    pause
    exit /b 1
)

REM Check if cloudflared exists
if not exist "D:\Thesis\D_A_GeoFormer\cloudflared.exe" (
    echo ERROR: cloudflared.exe not found. Please download it first.
    pause
    exit /b 1
)

echo [1/3] Checking environment...
REM Secrets live in .env.worker (git-ignored by the .env* rule), never in this file.
REM Copy .env.worker.example to .env.worker and fill it in.
if not exist "%~dp0.env.worker" (
    echo ERROR: .env.worker not found. Copy .env.worker.example and fill in GEOFORMER_WORKER_TOKEN.
    pause
    exit /b 1
)
for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%~dp0.env.worker") do set "%%A=%%B"
if "%GEOFORMER_WORKER_TOKEN%"=="" (
    echo ERROR: GEOFORMER_WORKER_TOKEN is empty in .env.worker.
    pause
    exit /b 1
)
set GEOFORMER_PYTHON=D:\Thesis\D_A_GeoFormer\.venv312\Scripts\python.exe
set DASHBOARD_URL=https://geoformer.vercel.app
echo   GEOFORMER_WORKER_TOKEN: set
echo   DASHBOARD_URL: %DASHBOARD_URL%
echo.

echo [2/3] Starting Cloudflare Tunnel...
echo Starting cloudflared tunnel for worker webhook...
echo The tunnel URL will be displayed below - copy it for Vercel env vars.
echo.
start "cloudflared-tunnel" /min "D:\Thesis\D_A_GeoFormer\cloudflared.exe" tunnel --url http://localhost:8765 --name geoformer-worker

echo.
echo [3/3] Starting geoformer worker...
echo The worker will listen on http://localhost:8765
echo Webhook endpoint: http://localhost:8765/webhook/train
echo.
start "geoformer-worker" /min "D:\Thesis\D_A_GeoFormer\.venv312\Scripts\geoformer.exe" worker --mode webhook --port 8765

echo.
echo ============================================================================
echo  SETUP COMPLETE
echo ============================================================================
echo.
echo NEXT STEPS:
echo 1. Wait ~10 seconds for services to start
echo 2. Get the Cloudflare Tunnel URL from the cloudflared window
echo    (look for "https://xxx.trycloudflare.com")
echo 3. In Vercel Project Settings > Environment Variables, add:
echo    TRAINING_DISPATCH_WEBHOOK_URL = https://xxx.trycloudflare.com/webhook/train
echo    TRAINING_DISPATCH_TOKEN       = (same value as GEOFORMER_WORKER_TOKEN in .env.worker)
echo    WORKER_PUBLIC_URL             = https://xxx.trycloudflare.com
echo    DATABASE_URL                  = (your Neon pooled connection string - keep it in Vercel only)
echo    BLOB_READ_WRITE_TOKEN         = (your Vercel Blob read-write token - keep it in Vercel only)
echo 4. Open https://geoformer.vercel.app -> Training tab
echo 5. Click "Start training" with your chosen preset (gpu/local/smoke)
echo 6. Monitor jobs at http://localhost:8765/jobs
echo.
echo ============================================================================
