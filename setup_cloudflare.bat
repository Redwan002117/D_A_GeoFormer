@echo off
REM Cloudflare Tunnel setup for geoformer-worker
REM Run this once to create a stable tunnel URL

echo ========================================
echo  Cloudflare Tunnel Setup for geoformer
echo ========================================
echo.

REM Step 1: Login to Cloudflare (opens browser)
echo Step 1 of 3: Logging into Cloudflare...
echo A browser window will open - please authorize cloudflared.
echo.
"D:\Thesis\D_A_GeoFormer\cloudflared.exe" tunnel login

echo.
echo Step 2 of 3: Creating tunnel 'geoformer-worker'...
"D:\Thesis\D_A_GeoFormer\cloudflared.exe" tunnel create geoformer-worker

echo.
echo Step 3 of 3: Route DNS...
echo NOTE: You need a domain registered with Cloudflare to route DNS.
echo If you don't have one, use 'cloudflared tunnel --url http://localhost:8765 --name geoformer-worker'
echo for a quick (semi-stable) tunnel.
echo.

echo Setup complete!
echo Next: Start the worker with: .venv312\Scripts\geoformer.exe worker --mode webhook --port 8765
echo Then run: cloudflared tunnel --url http://localhost:8765 --name geoformer-worker
