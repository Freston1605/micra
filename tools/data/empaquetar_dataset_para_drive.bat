@echo off
setlocal
cd /d "%~dp0..\.."
uv run --locked --no-sync python -m tools.data.dataset_transport pack --root data --manifest tools/data/split_manifest.py --out MICRA_dataset.zip
exit /b %errorlevel%
