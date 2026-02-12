<#
Setup virtual environment and install dependencies (PowerShell)
Usage:
  .\setup_env.ps1            # create venv and install requirements
  .\setup_env.ps1 -Force    # recreate venv
  .\setup_env.ps1 -Optional # also install optional packages (mlflow, torch cpu stub)
  .\setup_env.ps1 -TorchCpu  # install torch torchvision cpu build (may be large)
#>
param(
    [switch]$Force,
    [switch]$Optional,
    [switch]$TorchCpu
)

$venvDir = Join-Path $PSScriptRoot '..\venv' -Resolve
if ($Force -and (Test-Path $venvDir)) {
    Write-Host "Removing existing venv because -Force was passed..."
    Remove-Item -Recurse -Force $venvDir
}

if (-not (Test-Path $venvDir)) {
    Write-Host "Creating virtual environment at $venvDir"
    python -m venv $venvDir
} else {
    Write-Host "Virtual environment already exists at $venvDir"
}

# Activate venv for the current PowerShell session
$activate = Join-Path $venvDir 'Scripts\Activate'
if (Test-Path $activate) {
    Write-Host "Activating virtual environment..."
    & $activate
} else {
    Write-Warning "Activation script not found: $activate"
}

Write-Host "Upgrading pip and installing core requirements..."
python -m pip install --upgrade pip
if (Test-Path (Join-Path $PSScriptRoot '..\requirements.txt')) {
    pip install -r (Join-Path $PSScriptRoot '..\requirements.txt')
} else {
    Write-Warning "requirements.txt not found in project root. Installing core packages individually."
    pip install streamlit pandas numpy scikit-learn matplotlib shap joblib pillow flake8
}

if ($Optional) {
    Write-Host "Installing optional packages (mlflow)..."
    pip install mlflow
}

if ($TorchCpu) {
    Write-Host "Installing torch + torchvision (CPU wheels) - this may take a while..."
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
}

Write-Host "Setup complete. To run the app in this session, ensure the venv is activated and run:"
Write-Host "  streamlit run Hybrid_XAI_Crash_Risk_Dashboard3.py"
