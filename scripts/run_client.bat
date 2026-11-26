@echo off
rem Simulator-client runs on Windows for real hardware-in-the-loop (docs\laptop_setup.md).
rem Run in the Anaconda Prompt with the dronenav_client env active.
rem
rem   scripts\run_client.bat check
rem   scripts\run_client.bat echo        ORIN_IP:5555
rem   scripts\run_client.bat lockstep20  ORIN_IP:5555
rem   scripts\run_client.bat lockstep100 ORIN_IP:5555
rem   scripts\run_client.bat realtime100 ORIN_IP:5555
rem
rem Set the server's token first:  set DRONENAV_HIL_TOKEN=<token>
rem (PowerShell: $env:DRONENAV_HIL_TOKEN = "<token>")
setlocal
cd /d "%~dp0.."
set "STEP=%~1"
set "SERVER=%~2"
set "REF=--reference results\deploy\curriculum_s1\task_episodes.csv --reference-policy trt_fp16"

if /i "%STEP%"=="check" goto check
if "%SERVER%"=="" goto usage
if "%DRONENAV_HIL_TOKEN%"=="" echo WARNING: DRONENAV_HIL_TOKEN is not set; a server started with a token will refuse.
if /i "%STEP%"=="echo" goto echo
if /i "%STEP%"=="lockstep20" goto lockstep20
if /i "%STEP%"=="lockstep100" goto lockstep100
if /i "%STEP%"=="realtime100" goto realtime100
goto usage

:check
python scripts\check_client_env.py --save-depth results\hil\laptop_depth.png
goto end

:echo
python -m hil.net_echo client --server %SERVER% --out results\hil\laptop_echo.json
goto end

:lockstep20
python -m hil.client --server %SERVER% --mode lockstep --seeds 1000001000:20 --out results\hil\laptop_lockstep_20 %REF%
goto end

:lockstep100
python -m hil.client --server %SERVER% --mode lockstep --seeds 1000001000:100 --out results\hil\laptop_lockstep_100 %REF%
goto end

:realtime100
python -m hil.client --server %SERVER% --mode realtime --deadline-ms 40 --seeds 1000001000:100 --out results\hil\laptop_realtime_100 %REF%
goto end

:usage
echo usage: scripts\run_client.bat check
echo        scripts\run_client.bat echo^|lockstep20^|lockstep100^|realtime100 ORIN_IP:PORT
exit /b 2

:end
exit /b %errorlevel%
