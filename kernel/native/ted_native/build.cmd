@echo off
rem Builds and installs the TED accelerator for the selected CPython interpreter.
setlocal DisableDelayedExpansion
set "PYO3_PYTHON=%~f1"
if not defined PYO3_PYTHON (
    for /f "delims=" %%I in ('py -3.12 -c "import sys; print(sys.executable)"') do set "PYO3_PYTHON=%%I"
)
if not defined PYO3_PYTHON (
    echo Python 3.12 was not found by the py launcher.
    exit /b 1
)
set "TED_NATIVE_SUFFIX="
for /f "delims=" %%I in ('call "%PYO3_PYTHON%" -c "from importlib.machinery import EXTENSION_SUFFIXES; print(EXTENSION_SUFFIXES[0])"') do set "TED_NATIVE_SUFFIX=%%I"
if not defined TED_NATIVE_SUFFIX (
    echo Could not read the extension suffix from "%PYO3_PYTHON%".
    exit /b 1
)
set "TED_NATIVE_TARGET=target\%TED_NATIVE_SUFFIX:~1,-4%"
rem rustc embeds the cargo registry source paths under the user profile for panic messages;
rem remap the profile so a shipped module never carries the builder's user name.
set "RUSTFLAGS=%RUSTFLAGS% --remap-path-prefix=%USERPROFILE%=~"
pushd "%~dp0" || exit /b 1
cargo build --locked --release --target-dir "%TED_NATIVE_TARGET%"
if errorlevel 1 (
    popd
    exit /b 1
)
if exist "..\..\eaw_formats\_ted_native.pyd" (
    del "..\..\eaw_formats\_ted_native.pyd"
    if exist "..\..\eaw_formats\_ted_native.pyd" (
        echo Could not remove the legacy untagged _ted_native.pyd.
        popd
        exit /b 1
    )
)
copy /y "%TED_NATIVE_TARGET%\release\_ted_native.dll" "..\..\eaw_formats\_ted_native%TED_NATIVE_SUFFIX%"
set "TED_NATIVE_RESULT=%ERRORLEVEL%"
popd
exit /b %TED_NATIVE_RESULT%
