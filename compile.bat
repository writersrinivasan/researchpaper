@echo off
echo =============================================
echo  Compiling badminton prediction paper
echo =============================================

:: Run twice so cross-references and figure numbers resolve
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

if %ERRORLEVEL% EQU 0 (
    echo.
    echo SUCCESS: main.pdf created.
    start main.pdf
) else (
    echo.
    echo ERROR: Check main.log for details.
    pause
)
