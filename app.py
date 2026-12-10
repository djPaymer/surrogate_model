"""PyQt desktop viewer for microwave filter surrogate predictions."""
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PyQt6.QtCore import QProcess, Qt
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QMainWindow, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from utils.responses import CHANNELS, score_responses
from utils.s2p import EXPECTED_F_HZ, read_sample

ROOT = Path(__file__).resolve().parent
# Directory, prediction entry point, checkpoint pattern, test metric key.
METHODS = {
    "KAN + PCA": ("kan + pca", "pca_kan.py", "model.pt", "kan_and_pca"),
    "MLP + PCA": ("mlp + pca", "pca_mlp_64.py", "model_*.pt", "mlp_and_pca"),
    "Кригинг + PCA": ("kriging + pca", "pca_kriging.py", "model.npz", "kriging_and_pca"),
    "Локальный ансамбль + PCA": ("local ensemble + pca", "local_ensemble.py", "model.npz", "test"),
    "Полиномиальная Ridge + PCA": ("polynomial ridge + pca", "pca_polynomial.py", "model.joblib", "test"),
    "Kernel Ridge + PCA": ("kernel ridge + pca", "pca_kernel.py", "model.joblib", "test"),
    "Градиентный бустинг + PCA": ("gradient boosting + pca", "pca_boost.py", "model.joblib", "test"),
    "Частотная MLP": ("frequency mlp", "frequency_mlp.py", "model.joblib", "test"),
    "Vector Fitting": ("vector fitting", "vector_fitting.py", "model.joblib", "test"),
}


def channels(s):
    return s[:, [0, 1, 1], [0, 0, 1]]


def test_summary(model, metric_key):
    path = next(model.parent.glob("metrics*.json"), None)
    if path is None:
        return "Метрики прогона отсутствуют"
    metrics = json.loads(path.read_text(encoding="utf-8")).get(metric_key, {})
    overall = metrics.get("overall", metrics)
    if overall.get("r2") is None or overall.get("magnitude_mae") is None:
        return "Метрики прогона отсутствуют"
    return f"MAE   {overall['magnitude_mae']:.5f}     ·     R²   {overall['r2']:.5f}"


class FilterWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("СВЧ-фильтр · Суррогатные модели")
        self.resize(1130, 740)
        self.file = None
        self.process = QProcess(self)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.temp = TemporaryDirectory(prefix="filter-viewer-")
        self.output = Path(self.temp.name) / "prediction.npz"

        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(20, 20, 20, 20)
        self.panel = QFrame()
        self.panel.setFixedWidth(315)
        side = QVBoxLayout(self.panel)
        side.setSpacing(12)
        layout.addWidget(self.panel)
        title = QLabel("Прогноз S-параметров")
        title.setStyleSheet("font-size: 21px; font-weight: bold")
        side.addWidget(title)
        self.open_button = QPushButton("Открыть файл .s2p…")
        self.open_button.clicked.connect(self.choose_file)
        side.addWidget(self.open_button)
        self.filename = QLabel("Файл не выбран")
        self.filename.setWordWrap(True)
        side.addWidget(self.filename)
        self.method = QComboBox()
        self.method.addItems(METHODS)
        self.run = QComboBox()
        form = QFormLayout()
        form.addRow("Метод", self.method)
        form.addRow("Прогон", self.run)
        side.addLayout(form)
        self.calculate = QPushButton("Рассчитать прогноз")
        self.calculate.setStyleSheet("padding: 8px; font-weight: bold")
        self.calculate.clicked.connect(self.start)
        side.addWidget(self.calculate)
        self.status = QLabel()
        self.status.setWordWrap(True)
        side.addWidget(self.status)
        side.addWidget(QLabel("<b>Ошибки на выбранном файле</b>"))
        self.errors = QLabel("—")
        self.errors.setTextFormat(Qt.TextFormat.RichText)
        side.addWidget(self.errors)
        side.addWidget(QLabel("<b>Тестовая выборка прогона</b>"))
        self.test = QLabel()
        self.test.setWordWrap(True)
        side.addWidget(self.test)
        side.addStretch()
        self.figure = Figure(layout="constrained", facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas, 1)
        self.axes = self.figure.subplots(3, 1, sharex=True)
        self.method.currentIndexChanged.connect(self.refresh_runs)
        self.run.currentIndexChanged.connect(self.reset)
        self.refresh_runs()

    def refresh_runs(self):
        folder, _, pattern, _ = METHODS[self.method.currentText()]
        models = sorted((ROOT / "methods" / folder / "output").glob(f"*/{pattern}"), reverse=True)
        self.run.blockSignals(True)
        self.run.clear()
        for model in models:
            self.run.addItem(model.parent.name, model)
        self.run.blockSignals(False)
        self.reset()

    def draw(self, frequency=None, actual=None, predicted=None):
        for i, (name, axis) in enumerate(zip(CHANNELS, self.axes)):
            axis.clear()
            axis.set_ylabel(f"|{name}|, дБ")
            axis.grid(True, alpha=0.2)
            axis.yaxis.set_major_locator(MaxNLocator(5))
            if frequency is not None:
                for values, style, color, label in (
                    (actual, "-", "#265992", "Файл"), (predicted, "--", "#c85825", "Прогноз"),
                ):
                    db = 20 * np.log10(np.maximum(np.abs(values[:, i]), 1e-12))
                    axis.plot(frequency / 1e9, db, style, color=color, linewidth=1.5, label=label)
                if i == 0:
                    axis.legend(loc="upper right", ncol=2)
            else:
                axis.set_xlim(EXPECTED_F_HZ[[0, -1]] / 1e9)
        self.axes[-1].set_xlabel("Частота, ГГц")
        self.canvas.draw_idle()

    def reset(self):
        model = self.run.currentData()
        self.errors.setText("—")
        self.status.setText("" if model else "Добавьте обученную модель в output выбранного метода.")
        self.calculate.setEnabled(bool(self.file and model))
        try:
            self.test.setText(test_summary(model, METHODS[self.method.currentText()][3]) if model else "—")
        except (OSError, ValueError, KeyError, TypeError):
            self.test.setText("Не удалось прочитать метрики прогона")
        self.draw()

    def choose_file(self):
        directory = ROOT / "data"
        path, _ = QFileDialog.getOpenFileName(self, "Выберите файл фильтра", str(directory if directory.is_dir() else Path.home()), "Touchstone (*.s2p *.S2P)")
        if path:
            self.file = Path(path)
            self.filename.setText(self.file.name)
            self.filename.setToolTip(str(self.file))
            self.reset()

    def start(self):
        self.reset()
        try:
            with self.file.open(encoding="utf-8-sig") as stream:
                options = next((line.strip()[1:].split("!", 1)[0].upper().split()
                                for line in stream if line.lstrip().startswith("#")), [])
            if options[:3] != ["GHZ", "S", "RI"]:
                raise ValueError("Ожидается файл Touchstone набора с заголовком # GHz S RI.")
            geometry, self.frequency, self.actual = read_sample(self.file)
            if not np.allclose(self.frequency, EXPECTED_F_HZ, rtol=0, atol=1):
                raise ValueError("Частотная сетка файла отличается от сетки моделей.")
            self.output.unlink(missing_ok=True)
        except (OSError, ValueError) as exc:
            self.status.setText(f"Ошибка чтения файла. {exc}")
            return
        folder, script, _, _ = METHODS[self.method.currentText()]
        self.panel.setEnabled(False)
        self.status.setText("Выполняется прогноз…")
        worker = (["--predict-method", self.method.currentText()] if getattr(sys, "frozen", False)
                  else [str(ROOT / "methods" / folder / "src" / script), "predict"])
        self.process.start(sys.executable, [
            *worker,
            "--model", str(self.run.currentData()), "--geometry", *map(str, geometry),
            "--output", str(self.output),
        ])

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.panel.setEnabled(True)
            self.status.setText(self.process.errorString())

    def finished(self, code, exit_status):
        self.panel.setEnabled(True)
        stderr = bytes(self.process.readAllStandardError()).decode(errors="replace").strip()
        self.process.readAllStandardOutput()
        try:
            if code or exit_status != QProcess.ExitStatus.NormalExit:
                raise ValueError(stderr.splitlines()[-1] if stderr else "Процесс модели остановлен.")
            with np.load(self.output, allow_pickle=False) as archive:
                s = archive["s"]
                if s.shape == (1, 2001, 2, 2):
                    s = s[0]
                if s.shape != self.actual.shape or not np.isfinite(s).all():
                    raise ValueError("Некорректная S-матрица модели.")
                if not np.allclose(self.frequency, archive["frequency_hz"], atol=1, rtol=0):
                    raise ValueError("Частотные сетки файла и модели различаются.")
            actual, predicted = channels(self.actual), channels(s)
            score = score_responses(actual[None], predicted[None])
            squared = np.abs(actual - predicted)**2
            rows = []
            for i, name in enumerate(CHANNELS):
                rows.append((name, score["by_channel"][name]["magnitude_mae"], np.sqrt(squared[:, i].mean())))
            rows.append(("Все", score["overall"]["magnitude_mae"], np.sqrt(squared.mean())))
            self.errors.setText("<table cellspacing='6'><tr><th>Канал</th><th>MAE |S|</th><th>RMSE S</th></tr>"
                                + "".join(f"<tr><td>{name}</td><td>{mae:.5f}</td><td>{rmse:.5f}</td></tr>"
                                          for name, mae, rmse in rows) + "</table>")
            self.errors.setToolTip("MAE по линейным модулям. RMSE по комплексным S-параметрам.")
            self.draw(self.frequency, actual, predicted)
            self.status.setText("Прогноз готов")
        except (OSError, ValueError, KeyError) as exc:
            self.status.setText(f"Ошибка прогноза. {exc}")

    def closeEvent(self, event):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished()
        self.temp.cleanup()
        super().closeEvent(event)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--predict-method"]:
        folder, script, _, _ = METHODS[sys.argv[2]]
        entry = ROOT / "methods" / folder / "src" / script
        sys.path.insert(0, str(entry.parent))
        sys.argv = [str(entry), "predict", *sys.argv[3:]]
        runpy.run_path(str(entry), run_name="__main__")
        sys.exit(0)
    app = QApplication(sys.argv)
    window = FilterWindow()
    window.show()
    sys.exit(app.exec())
