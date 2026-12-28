@echo off
setlocal enabledelayedexpansion
title MentorPi Host Control Console

echo ============================================================
echo   MentorPi Smart Disinfection Car - Host UI Launcher
echo ============================================================
echo.

set "CAR_IP="
set "CONN_TYPE="

echo [1/4] Detecting car connection (Wired 192.168.10.200 / Wi-Fi 192.168.149.1)...
powershell -NoProfile -Command "$c=New-Object System.Net.Sockets.TcpClient; try { $ar=$c.BeginConnect('192.168.10.200',22,$null,$null); if($ar.AsyncWaitHandle.WaitOne(800,$false) -and $c.Connected){exit 0} } catch {} finally {$c.Close()}; exit 1" >nul 2>&1
if !errorlevel! equ 0 (
    set "CAR_IP=192.168.10.200"
    set "CONN_TYPE=Wired Ethernet"
) else (
    powershell -NoProfile -Command "$c=New-Object System.Net.Sockets.TcpClient; try { $ar=$c.BeginConnect('192.168.149.1',22,$null,$null); if($ar.AsyncWaitHandle.WaitOne(800,$false) -and $c.Connected){exit 0} } catch {} finally {$c.Close()}; exit 1" >nul 2>&1
    if !errorlevel! equ 0 (
        set "CAR_IP=192.168.149.1"
        set "CONN_TYPE=Wi-Fi AP (HW-5401CEB6)"
    )
)

if "!CAR_IP!"=="" (
    echo.
    echo [ERROR] Car not found! Please check:
    echo   - Wired : Ethernet cable plugged in, PC IP in 192.168.10.x
    echo   - Wi-Fi : PC connected to HW-5401CEB6 (192.168.149.1)
    echo.
    pause
    exit /b 1
)

echo       Found car: !CAR_IP! (!CONN_TYPE!)
echo.

echo [2/4] Checking Host UI service on port 8088...
powershell -NoProfile -Command "try { $null = Invoke-RestMethod -Uri 'http://!CAR_IP!:8088/api/status' -TimeoutSec 2; exit 0 } catch { exit 1 }" >nul 2>&1
if !errorlevel! equ 0 (
    echo       Host UI is already running.
) else (
    echo [3/4] Starting disinfect_car inside MentorPi container via SSH...
    ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new pi@!CAR_IP! "docker exec -d -u ubuntu MentorPi /home/ubuntu/disinfect_deploy/20261226_164356/start_bg.sh"
    if !errorlevel! neq 0 (
        echo [ERROR] SSH start failed. Check SSH key or MentorPi container.
        pause
        exit /b 1
    )
    echo       Waiting for ROS 2 nodes to come online...
    set "READY=0"
    for /L %%i in (1,1,12) do (
        if !READY! equ 0 (
            timeout /t 1 /nobreak >nul
            powershell -NoProfile -Command "try { $null = Invoke-RestMethod -Uri 'http://!CAR_IP!:8088/api/status' -TimeoutSec 1; exit 0 } catch { exit 1 }" >nul 2>&1
            if !errorlevel! equ 0 set "READY=1"
        )
    )
)

echo.
echo [4/4] Opening browser: http://!CAR_IP!:8088/
start "" "http://!CAR_IP!:8088/"

echo.
echo ============================================================
echo   URL : http://!CAR_IP!:8088/ (!CONN_TYPE!)
echo   Press any key to close this window (car keeps running).
echo ============================================================
pause >nul