@echo off
setlocal
set "TR_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "TR_DXSDK=C:\Program Files (x86)\Microsoft DirectX SDK (June 2010)"
if not exist "%TR_VCVARS%" (
    echo Missing Visual Studio 2022 Build Tools: "%TR_VCVARS%"
    exit /b 1
)
if not exist "%TR_DXSDK%\Include\d3dx9.h" (
    echo Missing June 2010 DirectX SDK: "%TR_DXSDK%"
    exit /b 1
)
call "%TR_VCVARS%"
if errorlevel 1 exit /b 1
rem /I is searched BEFORE INCLUDE by MSVC. Append DX to preserve Windows SDK precedence.
set "INCLUDE=%INCLUDE%;%TR_DXSDK%\Include"
pushd "%~dp0"
if not exist "..\..\tededit\native" mkdir "..\..\tededit\native"
if not exist "build" mkdir "build"
rem windows.h comes first in the source; vcvars supplies the Windows SDK paths.
cl /nologo /LD /O2 /EHsc /W4 /std:c++17 /MD ^
    /Fo"build\tedrender.obj" /Fd"build\tedrender.pdb" tedrender.cpp ^
    /link /LIBPATH:"%TR_DXSDK%\Lib\x64" d3d9.lib d3dx9.lib user32.lib ^
    /OUT:"..\..\tededit\native\tedrender.dll" /IMPLIB:"build\tedrender.lib" /PDB:"build\tedrender-link.pdb"
set "TR_RESULT=%ERRORLEVEL%"
popd
exit /b %TR_RESULT%
