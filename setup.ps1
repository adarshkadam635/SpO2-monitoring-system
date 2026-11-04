param(
    [switch]$SkipTraining,
    [string]$IndexUrl = 'https://pypi.org/simple'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    & py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.12 environment.' }
}
$previousNoIndex = $env:PIP_NO_INDEX
try {
    $env:PIP_NO_INDEX = '0'
    & $projectPython -m pip install -r requirements-training.txt --index-url $IndexUrl --timeout 60 --retries 3
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check network access to the configured registry and its file server.' }
    & $projectPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
    & $projectPython -m pip freeze | Set-Content -Encoding ascii -LiteralPath requirements-lock.txt
    if (-not $SkipTraining) {
        & $projectPython train.py
        if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
        & $projectPython -m unittest discover -s tests -v
        if ($LASTEXITCODE -ne 0) { throw 'Verification failed.' }
    }
    Write-Output 'Setup complete. Run .venv\Scripts\python.exe app.py to open the dashboard.'
} finally {
    $env:PIP_NO_INDEX = $previousNoIndex
}
