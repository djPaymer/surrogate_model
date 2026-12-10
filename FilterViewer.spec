# Build on macOS with .venv/bin/python -m PyInstaller FilterViewer.spec
from pathlib import Path

root = Path(SPECPATH)
methods = root / 'methods'
assets = list(methods.glob('*/src/*.py'))
for pattern in ('model*.pt', 'model.npz', 'model.joblib', 'metrics*.json'):
    assets.extend(methods.glob('*/output/[0-9]*/' + pattern))
data = [(str(path), str(path.parent.relative_to(root))) for path in assets]
a = Analysis([str(root / 'app.py')], pathex=[str(root)], datas=data,
             hiddenimports=['torch', 'utils.prepare_data', 'utils.ridge', 'utils.surrogate_cli',
                            'sklearn.kernel_ridge', 'sklearn.tree', 'sklearn.linear_model',
                            'sklearn.pipeline', 'sklearn.preprocessing', 'joblib', 'tzdata'],
             hooksconfig={'matplotlib': {'backends': ['QtAgg', 'Agg']}},
             excludes=['tkinter', 'PySide6', 'IPython', 'pytest'])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='FilterViewer', console=False)
collection = COLLECT(exe, a.binaries, a.datas, name='FilterViewer')
app = BUNDLE(collection, name='FilterViewer.app', bundle_identifier='local.filterviewer.desktop',
             info_plist={'CFBundleDisplayName': 'Суррогатные модели СВЧ-фильтра',
                         'NSHighResolutionCapable': True})
