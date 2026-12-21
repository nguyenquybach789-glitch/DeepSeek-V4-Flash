@echo off
setlocal
pushd "%~dp0" || exit /b 1
where mingw32-make.exe >nul 2>&1
if errorlevel 1 (
    where make.exe >nul 2>&1
    if errorlevel 1 (
        echo GNU Make missing. Install mingw32-make or make and check PATH.
        popd
        exit /b 1
    )
    make.exe %*
) else (
    mingw32-make.exe %*
)
set "status=%errorlevel%"
popd
exit /b %status%
