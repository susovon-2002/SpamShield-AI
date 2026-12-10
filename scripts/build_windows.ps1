$ErrorActionPreference = 'Stop'
$buildEnv = Join-Path $env:TEMP 'SpamShieldAI-build-venv'
$buildPython = Join-Path $buildEnv 'Scripts\python.exe'
if (-not (Test-Path $buildPython)) { python -m venv $buildEnv }
& $buildPython -c "import numpy, scipy, sklearn, joblib, PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $buildPython -m pip install numpy==2.4.3 scipy==1.17.1 scikit-learn==1.8.0 joblib==1.5.3 pyinstaller==6.22.3
}
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$workPath = Join-Path $env:TEMP 'SpamShieldAI-pyinstaller-work'
$distPath = Join-Path $repoRoot 'dist'
$specPath = Join-Path $repoRoot 'build\specs'
New-Item -ItemType Directory -Force -Path $workPath,$distPath,$specPath | Out-Null
Push-Location $repoRoot
try {
    & $buildPython -m PyInstaller --noconfirm --clean --windowed --onefile --name SpamShieldAI --workpath $workPath --distpath $distPath --specpath $specPath --hidden-import sklearn.pipeline --hidden-import sklearn.feature_extraction.text --hidden-import sklearn.feature_extraction._stop_words --hidden-import sklearn.svm._classes --hidden-import sklearn.svm._base --hidden-import sklearn.calibration --hidden-import sklearn.linear_model._logistic --hidden-import sklearn.linear_model._base --hidden-import sklearn.naive_bayes --hidden-import sklearn.preprocessing --hidden-import sklearn.utils._cython_blas --hidden-import scipy.sparse --hidden-import scipy.sparse._csr --hidden-import scipy.special._ufuncs --add-data "$repoRoot\models\desktop\sms_text.joblib;models/desktop" --add-data "$repoRoot\models\desktop\email_text.joblib;models/desktop" --add-data "$repoRoot\models\desktop\url_text.joblib;models/desktop" --add-data "$repoRoot\reports\evaluation\sms_model_card.json;reports/evaluation" --add-data "$repoRoot\reports\evaluation\email_model_card.json;reports/evaluation" --add-data "$repoRoot\reports\evaluation\url_model_card.json;reports/evaluation" (Join-Path $repoRoot 'run_desktop.py')
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
