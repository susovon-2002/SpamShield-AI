# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['run_desktop.py'],
    pathex=[],
    binaries=[],
    datas=[('models/desktop', 'models/desktop'), ('reports/evaluation', 'reports/evaluation')],
    hiddenimports=['sklearn.pipeline', 'sklearn.feature_extraction.text', 'sklearn.feature_extraction._stop_words', 'sklearn.svm._classes', 'sklearn.svm._base', 'sklearn.calibration', 'sklearn.linear_model._logistic', 'sklearn.linear_model._base', 'sklearn.naive_bayes', 'sklearn.preprocessing', 'sklearn.utils._cython_blas', 'scipy.sparse', 'scipy.sparse._csr', 'scipy.special._ufuncs'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='SpamShieldAI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
