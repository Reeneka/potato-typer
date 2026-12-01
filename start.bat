@echo off
setlocal
cd /d "%~dp0"

echo ===================================================
echo               Manga Typesetter
echo ===================================================
echo.

:: Detect Python executable (py launcher or python)
where py >nul 2>nul && (set PY=py) || (set PY=python)

%PY% --version >nul 2>nul || goto nopy
if not exist server.py goto noserver

echo Checking dependencies (opencv, numpy, manga-ocr).
echo The FIRST run downloads a lot (PyTorch for manga-ocr) and can take
echo several minutes. Later runs are quick. Please wait...
echo.
%PY% -m pip install opencv-python-headless numpy pillow manga-ocr

echo.
echo Starting the editor server at http://127.0.0.1:8765
echo Keep this window open while you work.
echo.

%PY% server.py
goto end

:nopy
echo.
echo [ERROR] Python was not found.
echo Please install Python from https://www.python.org/
echo Ensure you check "Add python.exe to PATH" during setup.
goto end

:noserver
echo.
echo [ERROR] server.py was not found in the current directory.
echo If you downloaded a zip archive, please extract all files before running.
goto end

:end
echo.
pause

