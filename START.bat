@echo off
setlocal enabledelayedexpansion

REM =========================================
REM   Ideenbatterie – STARTER (Windows)
REM   Doppelklick zum Starten.
REM   Installiert fehlende Abhaengigkeiten automatisch.
REM =========================================

REM ====== ANPASSEN (nur bei Bedarf) ======
set "START_MODE=question"   & REM idea | question | answer
set "SCREEN_X=0"            & REM x-Offset des Kiosk-Monitors (0 = Hauptmonitor)
set "SCREEN_Y=0"
REM ========================================

set "SCRIPT_DIR=%~dp0"
set "VENV_DIR=%SCRIPT_DIR%.venv"

echo.
echo ==========================================
echo    Ideenbatterie ^|  Setup ^& Start
echo ==========================================
echo.

REM --- pyenv-win initialisieren (falls vorhanden) ---
set "PYENV_ROOT=%USERPROFILE%\.pyenv\pyenv-win"
if exist "%PYENV_ROOT%\bin" (
    set "PATH=%PYENV_ROOT%\bin;%PYENV_ROOT%\shims;%PATH%"
)

REM --- Basis-Python finden (mind. 3.9, kein Windows-Store-Stub) ---
set "BASE_PYTHON="
for %%p in (python3.exe python.exe py.exe) do (
    if not defined BASE_PYTHON (
        where %%p >nul 2>&1
        if not errorlevel 1 (
            %%p -c "import sys; exit(0 if sys.version_info>=(3,9) else 1)" >nul 2>&1
            if not errorlevel 1 (
                %%p -c "import sys; exit(0 if sys.executable else 1)" >nul 2>&1
                if not errorlevel 1 (
                    for /f "delims=" %%e in ('%%p -c "import sys; print(sys.executable)" 2^>nul') do (
                        if not "%%e"=="" set "BASE_PYTHON=%%e"
                    )
                )
            )
        )
    )
)
if not defined BASE_PYTHON (
    echo [FEHLER] Python 3.9+ nicht gefunden.
    echo Bitte von https://www.python.org installieren ^(NICHT aus dem Windows Store^).
    echo Beim Installieren Haken bei "Add Python to PATH" setzen!
    pause & exit /b 1
)
echo [OK] Python: %BASE_PYTHON%

REM --- Korrupte .venv entfernen falls Scripts\python.exe fehlt ---
if exist "%VENV_DIR%" (
    if not exist "%VENV_DIR%\Scripts\python.exe" (
        echo [..] Unvollstaendige .venv gefunden – wird entfernt und neu erstellt ...
        rmdir /s /q "%VENV_DIR%"
    )
)

REM --- Virtuelle Umgebung erstellen falls nicht vorhanden ---
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [..] Erstelle virtuelle Umgebung in .venv ...
    echo     ^(Windows Defender scannt neue Dateien -- das kann 30-60s dauern^)

    set "VENV_OK=0"
    for /l %%i in (1,1,3) do (
        if "!VENV_OK!"=="0" (
            if %%i gtr 1 (
                echo [..] Versuch %%i von 3 ...
                timeout /t 5 /nobreak >nul
            )
            rmdir /s /q "%VENV_DIR%" >nul 2>&1
            "%BASE_PYTHON%" -m venv "%VENV_DIR%" 2>nul
            if exist "%VENV_DIR%\Scripts\python.exe" set "VENV_OK=1"
        )
    )

    if "!VENV_OK!"=="0" (
        echo [..] Standard-venv fehlgeschlagen, versuche --without-pip ...
        rmdir /s /q "%VENV_DIR%" >nul 2>&1
        timeout /t 3 /nobreak >nul
        "%BASE_PYTHON%" -m venv --without-pip "%VENV_DIR%"
        if exist "%VENV_DIR%\Scripts\python.exe" (
            "%VENV_DIR%\Scripts\python.exe" -m ensurepip --upgrade >nul 2>&1
            set "VENV_OK=1"
        )
    )

    if "!VENV_OK!"=="0" (
        echo.
        echo [FEHLER] Virtuelle Umgebung konnte nicht erstellt werden.
        echo Verwendetes Python: %BASE_PYTHON%
        echo.
        echo Moegliche Ursachen ^& Loesungen:
        echo   1. Antivirusprogramm ^(Windows Defender^) blockiert .venv
        echo      -^> Projektordner in Windows-Sicherheit als Ausnahme hinzufuegen
        echo   2. Python aus dem Windows Store ^(kein echtes Python^)
        echo      -^> Von python.org installieren, Haken bei "Add to PATH" setzen
        echo   3. Projekt liegt auf OneDrive / Netzlaufwerk
        echo      -^> Projekt in lokalen Ordner ^(z.B. C:\Ideenbatterie^) kopieren
        echo   4. Pfad enthaelt Sonderzeichen oder Leerzeichen
        echo      -^> Projekt in C:\Ideenbatterie verschieben
        echo.
        pause & exit /b 1
    )
    echo [OK] Virtuelle Umgebung erstellt.
) else (
    echo [OK] Virtuelle Umgebung vorhanden.
)

set "PYTHON=%VENV_DIR%\Scripts\python.exe"
set "PIP=%VENV_DIR%\Scripts\pip.exe"

REM --- pip aktualisieren ---
echo [..] Aktualisiere pip ...
"%PYTHON%" -m pip install --upgrade pip --quiet 2>nul
echo [OK] pip aktuell.

REM --- Fehlende Pakete pruefen ---
echo [..] Pruefe Python-Pakete ...
set "ANY_MISSING=0"
for %%p in (flask flask_cors hnswlib torch transformers sentencepiece) do (
    "%PYTHON%" -c "import %%p" >nul 2>&1
    if errorlevel 1 (
        echo     Fehlt: %%p
        set "ANY_MISSING=1"
    )
)

if "!ANY_MISSING!"=="1" (
    echo.
    echo [..] Installiere fehlende Pakete ...
    echo     (Beim ersten Start kann das einige Minuten dauern - PyTorch ist gross)
    echo.
    "%PIP%" install flask flask-cors hnswlib torch transformers sentencepiece --quiet
    if errorlevel 1 (
        echo.
        echo [FEHLER] Installation fehlgeschlagen.
        echo Bitte Internetverbindung pruefen und erneut versuchen.
        pause & exit /b 1
    )
    echo [OK] Alle Pakete installiert.
) else (
    echo [OK] Alle Pakete vorhanden.
)

REM --- Modell-Gewichte pruefen & herunterladen ---
set "MODEL_WEIGHTS=%SCRIPT_DIR%models\gte-multilingual-base-local\model.safetensors"
if not exist "%MODEL_WEIGHTS%" (
    echo [..] Modell-Gewichte nicht gefunden ^(model.safetensors, ca. 1.2 GB^).
    echo [..] Lade herunter von HuggingFace - das kann einige Minuten dauern ...
    if not exist "%SCRIPT_DIR%models\gte-multilingual-base-local" (
        mkdir "%SCRIPT_DIR%models\gte-multilingual-base-local"
    )
    curl -L -C - --progress-bar ^
      "https://huggingface.co/Alibaba-NLP/gte-multilingual-base/resolve/main/model.safetensors" ^
      -o "%MODEL_WEIGHTS%"
    if errorlevel 1 (
        echo [FEHLER] Download fehlgeschlagen.
        echo Bitte Internetverbindung pruefen und erneut versuchen.
        pause & exit /b 1
    )
    echo [OK] Modell-Gewichte heruntergeladen.
) else (
    echo [OK] Modell-Gewichte vorhanden.
)

REM --- Edge finden ---
set "EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if not exist "%EDGE%" set "EDGE=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
if not exist "%EDGE%" (
    echo [FEHLER] Microsoft Edge nicht gefunden.
    echo Bitte den Edge-Pfad im Script anpassen.
    pause & exit /b 1
)
echo [OK] Edge gefunden.

REM --- Alten Flask-Prozess auf Port 5001 beenden ---
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr " :5001 "') do (
    if not "%%a"=="0" (
        echo [..] Beende alten Prozess auf Port 5001 ^(PID %%a^) ...
        taskkill /PID %%a /F >nul 2>&1
    )
)
timeout /t 1 /nobreak >nul

REM --- Flask starten (minimiertes Fenster, Ausgabe in Logdatei) ---
echo.
echo [..] Starte Ideenbatterie-Server ...
set "LOGFILE=%SCRIPT_DIR%flask.log"
start /min "Ideenbatterie Server" cmd /c ""%PYTHON%" "%SCRIPT_DIR%app.py" > "%LOGFILE%" 2>&1"

REM --- Kurz warten damit ein sofortiger Absturz erkannt werden kann ---
timeout /t 2 /nobreak >nul

REM --- Warten bis Flask antwortet (max. 60 Sekunden) ---
set /a tries=0
:waitloop
curl -sf http://127.0.0.1:5001/health >nul 2>&1
if %errorlevel%==0 goto :ready

netstat -ano 2>nul | findstr ":5001" >nul 2>&1
if errorlevel 1 (
    findstr /i "error traceback modulenotfound" "%LOGFILE%" >nul 2>&1
    if not errorlevel 1 (
        echo.
        echo [FEHLER] Server ist abgestuerzt. Letzte Fehlermeldung:
        type "%LOGFILE%"
        echo.
        echo Starte manuell fuer Details:
        echo   "%PYTHON%" "%SCRIPT_DIR%app.py"
        pause & exit /b 1
    )
)

timeout /t 1 /nobreak >nul
set /a tries+=1
echo     Warte auf Server ... (%tries%s)
if %tries% lss 60 goto :waitloop

echo.
echo [FEHLER] Server hat nach 60 Sekunden nicht geantwortet.
if exist "%LOGFILE%" (
    echo Letzte Ausgabe aus flask.log:
    type "%LOGFILE%"
)
pause & exit /b 1

:ready
echo [OK] Server bereit ^(http://127.0.0.1:5001^)
echo.
echo [..] Oeffne Live-Graph ...

start "" "%EDGE%" ^
  --new-window ^
  --user-data-dir="%TEMP%\Ideenbatterie_edge_profile" ^
  --no-first-run ^
  --disable-features=Translate ^
  "http://localhost:5001/"

timeout /t 1 /nobreak >nul
echo [OK] Graph-Fenster gestartet.
echo.
echo [..] Oeffne Eingabestation ...

start "" "%EDGE%" ^
  --new-window ^
  --user-data-dir="%TEMP%\Ideenbatterie_edge_profile" ^
  --no-first-run ^
  --disable-features=Translate ^
  "http://localhost:5001/mode/%START_MODE%"

echo [OK] Eingabestation gestartet.
echo.
echo ==========================================
echo    Alles laeuft!
echo    Dieses Fenster offen lassen.
echo    Schliessen beendet den Server.
echo ==========================================
echo.

REM Fenster offen halten und Server ueberwachen
:keepalive
timeout /t 15 /nobreak >nul
curl -sf http://127.0.0.1:5001/health >nul 2>&1
if errorlevel 1 (
    echo [!!] Server nicht mehr erreichbar. Bitte neu starten.
    pause
)
goto :keepalive
