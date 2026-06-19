@echo off
setlocal

cd /d "%~dp0"
set "SAFE_DIR=%CD:\=/%"

echo ========================================
echo Current directory:
cd
echo ========================================
echo.

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set TODAY=%%i

set "MSG=%~1"
if not defined MSG (
    set "MSG=update RangeCOMPaCT %TODAY%"
)

echo Commit message: %MSG%
echo.

git -c safe.directory="%SAFE_DIR%" status
echo.

git -c safe.directory="%SAFE_DIR%" add -A

git -c safe.directory="%SAFE_DIR%" diff --cached --quiet
if %errorlevel%==0 (
    echo No staged changes to commit.
) else (
    git -c safe.directory="%SAFE_DIR%" commit -m "%MSG%"
    if errorlevel 1 (
        echo Commit failed.
        exit /b 1
    )
)

echo.
echo Fetching latest remote info...
git -c safe.directory="%SAFE_DIR%" fetch origin
if errorlevel 1 (
    echo Fetch failed.
    exit /b 1
)

echo.
echo Pulling with rebase...
git -c safe.directory="%SAFE_DIR%" ls-remote --exit-code --heads origin main >nul 2>nul
if %errorlevel%==0 (
    git -c safe.directory="%SAFE_DIR%" pull --rebase origin main
    if errorlevel 1 (
        echo.
        echo Pull rebase failed. You may need to resolve conflicts manually.
        exit /b 1
    )
) else (
    echo Remote main does not exist yet. Skipping pull.
)

echo.
echo Pushing to GitHub...
git -c safe.directory="%SAFE_DIR%" push -u origin main
if errorlevel 1 (
    echo.
    echo Push failed.
    exit /b 1
)

echo.
echo Done.
