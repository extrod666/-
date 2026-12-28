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

call :check_tcp 192.168.10.200 22
if !errorlevel! equ 0 (
    set "CAR_IP=192.168.10.200"
    set "CONN_TYPE=Wired Ethernet"
    goto :found_car
)

call :check_tcp 192.168.149.1 22
if !errorlevel! equ 0 (
    set "CAR_IP=192.168.149.1"
    set "CONN_TYPE=Wi-Fi AP (HW-5401CEB6)"
    goto :found_car
)

echo.
echo [ERROR] Car not found! Please check:
echo   - Wired : Ethernet cable plugged in, PC IP in 192.168.10.x
echo   - Wi-Fi : PC connected to HW-5401CEB6 (192.168.149.1)
echo.
pause
exit /b 1

:found_car
echo       Found car: !CAR_IP! (!CONN_TYPE!)
echo.

echo [2/4] Checking Host UI service on port 8088...
call :check_http !CAR_IP!
if !errorlevel! equ 0 (
    echo       Host UI is already running.
    goto :open_ui
)

echo [3/4] Starting disinfect_car inside MentorPi container via SSH...
ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new pi@!CAR_IP! "docker exec -d -u ubuntu MentorPi /home/ubuntu/disinfect_deploy/20261226_164356/start_bg.sh"
if !errorlevel! neq 0 (
    echo [ERROR] SSH start failed. Check SSH key or MentorPi container.
    pause
    exit /b 1
)

echo       Waiting for ROS 2 nodes to come online...
for /L %%i in (1,1,12) do (
    timeout /t 1 /nobreak >nul
    call :check_http !CAR_IP!
    if !errorlevel! equ 0 goto :open_ui
)

:open_ui
echo.
echo [4/4] Opening browser: http://!CAR_IP!:8088/
start "" "http://!CAR_IP!:8088/"

echo.
echo ============================================================
echo   URL : http://!CAR_IP!:8088/ (!CONN_TYPE!)
echo   Press any key to close this window (car keeps running).
echo ============================================================
pause >nul
exit /b 0

:check_tcp
powershell -NoProfile -Command "$c=New-Object System.Net.Sockets.TcpClient; try { $ar=$c.BeginConnect('%~1',%~2,$null,$null); if($ar.AsyncWaitHandle.WaitOne(800,$false) -and $c.Connected){exit 0} } catch {} finally {$c.Close()}; exit 1" >nul 2>&1
exit /b %errorlevel%

:check_http
curl.exe --noproxy "*" -m 2 -s -o NUL -f "http://%~1:8088/api/status" >nul 2>&1
exit /b %errorlevel%