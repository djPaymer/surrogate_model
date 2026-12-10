"""PyQt desktop viewer for microwave filter surrogate predictions."""
from __future__ import annotations

import html
import json
from importlib.metadata import distribution
import os
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

# PyInstaller may place the WebEngine helper below Versions/Resources on macOS.
# Set its actual location before Qt WebEngine is initialized.
if getattr(sys, "frozen", False) and sys.platform == "darwin":
    framework = Path(sys._MEIPASS) / "PyQt6/Qt6/lib/QtWebEngineCore.framework"
    helper = next(framework.rglob("QtWebEngineProcess"), None)
    resources = next(framework.rglob("qtwebengine_resources.pak"), None)
    if helper is not None:
        os.environ.setdefault("QTWEBENGINEPROCESS_PATH", str(helper))
    if resources is not None:
        os.environ.setdefault("QTWEBENGINE_RESOURCES_PATH", str(resources.parent))
        os.environ.setdefault("QTWEBENGINE_LOCALES_PATH", str(resources.parent / "qtwebengine_locales"))

from PyQt6.QtCore import QProcess, Qt, QUrl
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMainWindow, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)
from PyQt6.QtWebEngineWidgets import QWebEngineView

from utils.responses import CHANNELS, score_responses
from utils.s2p import (
    BASE_VALUES_MM, EXPECTED_F_HZ, PARAMETER_NAMES, read_sample,
    validate_geometry,
)

ROOT = Path(__file__).resolve().parent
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

STYLE = """
QMainWindow, QWidget { background: #f3f6f6; color: #18333a; }
QWidget#header { background: #12363d; }
QLabel { background: transparent; }
QLabel#brandMark {
    background: #e77845; color: #ffffff; border-radius: 10px;
    font-size: 15px; font-weight: 700; padding: 10px;
}
QLabel#appTitle { color: #f7fbfb; font-size: 24px; font-weight: 700; }
QLabel#appSubtitle { color: #b9cdcf; font-size: 12px; }
QLabel#headerBadge {
    color: #dce9e9; background: #20474e; border: 1px solid #345a61;
    border-radius: 12px; padding: 6px 12px; font-size: 11px;
}
QFrame#card, QFrame#metricCard, QFrame#plotCard, QFrame#comparisonCard {
    background: #ffffff; border: 1px solid #dde6e6; border-radius: 12px;
}
QLabel#sectionKicker {
    color: #648087; font-size: 10px; font-weight: 700; letter-spacing: 1px;
}
QLabel#sectionTitle { color: #18333a; font-size: 17px; font-weight: 700; }
QLabel#plotTitle { color: #18333a; font-size: 18px; font-weight: 700; }
QLabel#caption { color: #6c8288; font-size: 11px; }
QLabel#fieldLabel { color: #60777d; font-size: 10px; font-weight: 600; }
QLabel#metricValue { color: #163c43; font-size: 22px; font-weight: 700; }
QLabel#sourceBadge {
    color: #21636a; background: #e8f2f1; border: 1px solid #d2e6e3;
    border-radius: 10px; padding: 5px 10px; font-size: 11px; font-weight: 600;
}
QLabel#fileName { color: #2d6167; font-size: 11px; }
QComboBox, QDoubleSpinBox {
    background: #f8fafa; border: 1px solid #d5e0e1; border-radius: 7px;
    min-height: 34px; padding: 0 9px; color: #18333a; font-size: 12px;
    selection-background-color: #dcecea;
}
QComboBox:hover, QDoubleSpinBox:hover { border-color: #9fbabc; background: #ffffff; }
QComboBox:focus, QDoubleSpinBox:focus { border: 1px solid #27747a; }
QComboBox::drop-down { border: none; width: 25px; }
QComboBox QAbstractItemView {
    background: #ffffff; border: 1px solid #d5e0e1; selection-background-color: #e4f0ef;
    selection-color: #18333a; padding: 4px;
}
QPushButton {
    background: #ffffff; border: 1px solid #cedcde; border-radius: 7px;
    min-height: 35px; padding: 0 12px; color: #27555c; font-size: 12px; font-weight: 600;
}
QPushButton:hover { background: #edf5f4; border-color: #8fb1b4; }
QPushButton:pressed { background: #dcecea; }
QPushButton:disabled { background: #e8eded; color: #91a1a4; border-color: #e0e6e6; }
QPushButton#primaryButton {
    background: #e77845; color: #ffffff; border: 1px solid #e77845;
    min-height: 46px; font-size: 14px; font-weight: 700;
}
QPushButton#primaryButton:hover { background: #d96838; border-color: #d96838; }
QPushButton#primaryButton:pressed { background: #c85c31; }
QPushButton#primaryButton:disabled { background: #eab398; border-color: #eab398; color: #fff7f2; }
QPushButton#subtleButton { background: #f5f8f8; border-color: #e0e7e7; }
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #bdcbcb; border-radius: 3px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #8da7aa; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QProgressBar { background: #e4ebea; border: none; border-radius: 2px; max-height: 4px; }
QProgressBar::chunk { background: #e77845; border-radius: 2px; }
QToolTip { background: #18333a; color: #ffffff; border: none; padding: 6px; }
"""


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
    return (
        f"<span style='color:#6c8288'>MAE</span>&nbsp; <b>{overall['magnitude_mae']:.5f}</b>"
        f"&nbsp;&nbsp;&nbsp;<span style='color:#6c8288'>R²</span>&nbsp; <b>{overall['r2']:.5f}</b>"
    )


class FilterWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AltFilter — СВЧ-фильтр")
        self.resize(1420, 900)
        self.setMinimumSize(1120, 740)
        self.file = None
        self.frequency = None
        self.actual = None
        self.process = QProcess(self)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.temp = TemporaryDirectory(prefix="altfilter-")
        self.output = Path(self.temp.name) / "prediction.npz"
        self._syncing_geometry = False
        self._started_at = 0.0
        self.chart_ready = False
        self.chart_data = {}
        self.last_frequency = None
        self.last_actual = None
        self.last_predicted = None

        root = QWidget()
        self.setCentralWidget(root)
        page_layout = QVBoxLayout(root)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(0)
        page_layout.addWidget(self.make_header())

        body = QHBoxLayout()
        body.setContentsMargins(22, 20, 22, 16)
        body.setSpacing(20)
        page_layout.addLayout(body, 1)
        body.addWidget(self.make_sidebar())

        right = QVBoxLayout()
        right.setSpacing(14)
        body.addLayout(right, 1)
        right.addLayout(self.make_metrics())
        right.addWidget(self.make_plot(), 1)
        right.addWidget(self.make_comparison())

        footer = QHBoxLayout()
        footer.setContentsMargins(4, 0, 2, 0)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.RichText)
        self.status.setObjectName("caption")
        footer.addWidget(self.status, 1)
        self.elapsed = QLabel("")
        self.elapsed.setObjectName("caption")
        footer.addWidget(self.elapsed)
        right.addLayout(footer)

        self.setStyleSheet(STYLE)
        self.setup_chart()
        self.method.currentIndexChanged.connect(self.refresh_runs)
        self.run.currentIndexChanged.connect(self.reset_results)
        self.refresh_runs()
        self.set_geometry(BASE_VALUES_MM)
        self.reset_results()

        QShortcut(QKeySequence.StandardKey.Open, self, activated=self.choose_file)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.start)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.restore_nominal)

    def make_header(self):
        header = QWidget()
        header.setObjectName("header")
        header.setFixedHeight(82)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(26, 14, 26, 14)
        layout.setSpacing(13)
        mark = QLabel("AF")
        mark.setObjectName("brandMark")
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(mark)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel("AltFilter")
        title.setObjectName("appTitle")
        subtitle = QLabel("Суррогатное моделирование СВЧ-фильтра")
        subtitle.setObjectName("appSubtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        layout.addLayout(titles)
        layout.addStretch()
        badge = QLabel("2001 точка  ·  12,628–12,833 ГГц")
        badge.setObjectName("headerBadge")
        layout.addWidget(badge)
        return header

    def make_sidebar(self):
        container = QWidget()
        container.setFixedWidth(354)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar_content = QWidget()
        side = QVBoxLayout(self.sidebar_content)
        side.setContentsMargins(0, 0, 5, 0)
        side.setSpacing(12)
        side.addWidget(self.make_model_card())
        side.addWidget(self.make_geometry_card())
        side.addStretch()
        scroll.setWidget(self.sidebar_content)
        layout.addWidget(scroll, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.calculate = QPushButton("Рассчитать характеристики")
        self.calculate.setObjectName("primaryButton")
        self.calculate.setToolTip("Запустить прогноз для текущей геометрии · Ctrl+Enter")
        self.calculate.clicked.connect(self.start)
        layout.addWidget(self.calculate)
        return container

    def make_model_card(self):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 15, 16, 16)
        layout.setSpacing(9)
        kicker = QLabel("МОДЕЛЬ ПРОГНОЗА")
        kicker.setObjectName("sectionKicker")
        layout.addWidget(kicker)
        self.method = QComboBox()
        self.method.addItems(METHODS)
        self.method.setToolTip("Алгоритм суррогатной модели")
        layout.addWidget(self.method)
        run_label = QLabel("Обученный прогон")
        run_label.setObjectName("fieldLabel")
        layout.addWidget(run_label)
        self.run = QComboBox()
        layout.addWidget(self.run)
        metrics_title = QLabel("Качество на тестовой выборке")
        metrics_title.setObjectName("caption")
        layout.addWidget(metrics_title)
        self.test = QLabel("—")
        self.test.setTextFormat(Qt.TextFormat.RichText)
        self.test.setWordWrap(True)
        layout.addWidget(self.test)
        return card

    def make_geometry_card(self):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 15, 16, 16)
        layout.setSpacing(10)
        title_row = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(3)
        kicker = QLabel("ГЕОМЕТРИЯ ФИЛЬТРА")
        kicker.setObjectName("sectionKicker")
        title = QLabel("17 размеров, мм")
        title.setObjectName("sectionTitle")
        titles.addWidget(kicker)
        titles.addWidget(title)
        title_row.addLayout(titles)
        title_row.addStretch()
        layout.addLayout(title_row)
        description = QLabel("Диапазон каждого размера: номинал ±0,05 мм")
        description.setObjectName("caption")
        description.setWordWrap(True)
        layout.addWidget(description)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.open_button = QPushButton("Импорт из .s2p…")
        self.open_button.setToolTip("Загрузить размеры и исходный отклик из файла · Ctrl+O")
        self.open_button.clicked.connect(self.choose_file)
        actions.addWidget(self.open_button, 1)
        self.nominal_button = QPushButton("Номинал")
        self.nominal_button.setObjectName("subtleButton")
        self.nominal_button.setToolTip("Восстановить номинальные размеры · Ctrl+R")
        self.nominal_button.clicked.connect(self.restore_nominal)
        actions.addWidget(self.nominal_button)
        layout.addLayout(actions)
        self.filename = QLabel("Ручной ввод · номинальная геометрия")
        self.filename.setObjectName("fileName")
        self.filename.setWordWrap(True)
        layout.addWidget(self.filename)

        self.inputs = {}
        self.add_parameter_group(layout, "Длины резонаторов", PARAMETER_NAMES[:6], BASE_VALUES_MM[:6])
        self.add_parameter_group(layout, "Высоты ирисов", PARAMETER_NAMES[6:], BASE_VALUES_MM[6:])
        return card

    def add_parameter_group(self, parent, title, names, values):
        label = QLabel(title)
        label.setObjectName("fieldLabel")
        parent.addWidget(label)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        for index, (name, value) in enumerate(zip(names, values)):
            field = QWidget()
            field_layout = QVBoxLayout(field)
            field_layout.setContentsMargins(0, 0, 0, 0)
            field_layout.setSpacing(3)
            short_name = name.replace("cavity_", "").replace("iris_", "").upper()
            caption = QLabel(short_name)
            caption.setObjectName("fieldLabel")
            caption.setToolTip(name)
            spin = QDoubleSpinBox()
            spin.setObjectName("geometryInput")
            spin.setDecimals(4)
            spin.setRange(float(value - 0.05), float(value + 0.05))
            spin.setSingleStep(0.01)
            spin.setValue(float(value))
            spin.setSuffix(" мм")
            spin.setKeyboardTracking(False)
            spin.setToolTip(f"{name}: {value:.4f} ± 0,05 мм")
            spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            spin.valueChanged.connect(self.geometry_changed)
            self.inputs[name] = spin
            field_layout.addWidget(caption)
            field_layout.addWidget(spin)
            grid.addWidget(field, index // 2, index % 2)
        parent.addLayout(grid)

    def make_metrics(self):
        row = QHBoxLayout()
        row.setSpacing(12)
        self.metric_values = {}
        for key, caption in (
            ("s11", "Минимум |S11|"),
            ("frequency", "Частота минимума"),
            ("s21", "Максимум |S21|"),
        ):
            card = QFrame()
            card.setObjectName("metricCard")
            card.setMinimumHeight(82)
            layout = QVBoxLayout(card)
            layout.setContentsMargins(16, 12, 16, 12)
            layout.setSpacing(3)
            label = QLabel(caption)
            label.setObjectName("caption")
            value = QLabel("—")
            value.setObjectName("metricValue")
            self.metric_values[key] = value
            layout.addWidget(label)
            layout.addWidget(value)
            row.addWidget(card, 1)
        return row

    def make_plot(self):
        card = QFrame()
        card.setObjectName("plotCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(18, 13, 14, 4)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Частотные характеристики")
        title.setObjectName("plotTitle")
        self.plot_subtitle = QLabel("Модули S-параметров · интерактивные графики Plotly")
        self.plot_subtitle.setObjectName("caption")
        title_box.addWidget(title)
        title_box.addWidget(self.plot_subtitle)
        top.addLayout(title_box)
        top.addStretch()
        self.view_mode = QComboBox()
        self.view_mode.addItem("Модуль, дБ", "magnitude")
        self.view_mode.addItem("Фаза, °", "phase")
        self.view_mode.setMinimumWidth(116)
        self.view_mode.setToolTip("Переключение между модулем и фазой без повторного расчёта")
        self.view_mode.currentIndexChanged.connect(self.change_view)
        top.addWidget(self.view_mode, 0, Qt.AlignmentFlag.AlignTop)
        self.source_badge = QLabel("Ожидание расчёта")
        self.source_badge.setObjectName("sourceBadge")
        top.addWidget(self.source_badge, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)
        self.canvas = QWebEngineView()
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        layout.addWidget(self.canvas, 1)
        return card

    def make_comparison(self):
        self.comparison = QFrame()
        self.comparison.setObjectName("comparisonCard")
        layout = QHBoxLayout(self.comparison)
        layout.setContentsMargins(16, 11, 16, 11)
        layout.setSpacing(16)
        title = QLabel("Сравнение с исходным .s2p")
        title.setObjectName("fieldLabel")
        layout.addWidget(title)
        self.errors = QLabel("—")
        self.errors.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.errors, 1)
        self.comparison.hide()
        return self.comparison

    def setup_chart(self):
        page = Path(self.temp.name) / "spectrum.html"
        js = (ROOT / "ui/plotly.min.js" if getattr(sys, "frozen", False) else
              distribution("plotly").locate_file("plotly/package_data/plotly.min.js"))
        shutil.copyfile(js, page.with_name("plotly.min.js"))
        shutil.copyfile(ROOT / "ui/spectrum.html", page)
        self.canvas.loadFinished.connect(self.chart_loaded)
        self.canvas.load(QUrl.fromLocalFile(str(page)))

    def set_status(self, message, kind="neutral"):
        colors = {"neutral": "#648087", "working": "#d96838", "success": "#2a7b67", "error": "#bf4c43"}
        self.status.setText(f"<span style='color:{colors[kind]}'>●</span>&nbsp; {html.escape(message)}")

    def set_geometry(self, geometry):
        self._syncing_geometry = True
        try:
            for name, value in zip(PARAMETER_NAMES, geometry):
                self.inputs[name].setValue(float(value))
        finally:
            self._syncing_geometry = False

    def geometry(self):
        return np.array([self.inputs[name].value() for name in PARAMETER_NAMES], dtype=np.float64)

    def geometry_changed(self):
        if self._syncing_geometry:
            return
        self.actual = None
        self.frequency = None
        self.filename.setText("Ручной ввод · геометрия изменена")
        self.filename.setToolTip("Прогноз будет рассчитан только по введённым размерам")
        self.reset_results()

    def restore_nominal(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            return
        self.file = None
        self.actual = None
        self.frequency = None
        self.set_geometry(BASE_VALUES_MM)
        self.filename.setText("Ручной ввод · номинальная геометрия")
        self.filename.setToolTip("")
        self.reset_results()

    def refresh_runs(self):
        folder, _, pattern, _ = METHODS[self.method.currentText()]
        models = sorted((ROOT / "methods" / folder / "output").glob(f"*/{pattern}"), reverse=True)
        self.run.blockSignals(True)
        self.run.clear()
        for model in models:
            self.run.addItem(model.parent.name, model)
        self.run.blockSignals(False)
        self.reset_results()

    def reset_results(self):
        model = self.run.currentData()
        self.comparison.hide()
        self.errors.setText("—")
        self.elapsed.clear()
        for value in self.metric_values.values():
            value.setText("—")
        self.source_badge.setText("Ожидание расчёта")
        self.calculate.setEnabled(bool(model))
        self.set_status("Готово к расчёту" if model else "Добавьте обученную модель в output выбранного метода")
        try:
            self.test.setText(test_summary(model, METHODS[self.method.currentText()][3]) if model else "—")
        except (OSError, ValueError, KeyError, TypeError):
            self.test.setText("Не удалось прочитать метрики прогона")
        self.run.setToolTip(str(model) if model else "")
        self.draw()

    def change_view(self):
        phase = self.view_mode.currentData() == "phase"
        self.plot_subtitle.setText(
            "Фаза S-параметров · диапазон от −720° до +720°" if phase
            else "Модули S-параметров · интерактивные графики Plotly"
        )
        self.draw(self.last_frequency, self.last_actual, self.last_predicted)

    def draw(self, frequency=None, actual=None, predicted=None):
        self.last_frequency = frequency
        self.last_actual = actual
        self.last_predicted = predicted
        phase = self.view_mode.currentData() == "phase"

        def responses(values):
            if values is None:
                return [[], [], []]
            if phase:
                unwrapped = np.unwrap(np.angle(values.T), axis=-1)
                wrapped = (unwrapped + 2 * np.pi) % (4 * np.pi) - 2 * np.pi
                return np.degrees(wrapped).tolist()
            return (20 * np.log10(np.maximum(np.abs(values.T), 1e-12))).tolist()

        self.chart_data = {
            "range": (EXPECTED_F_HZ[[0, -1]] / 1e9).tolist(),
            "frequency": [] if frequency is None else (frequency / 1e9).tolist(),
            "actual": responses(actual),
            "predicted": responses(predicted),
            "hasComparison": actual is not None,
            "kind": "phase" if phase else "magnitude",
        }
        if self.chart_ready:
            self.render_chart()

    def render_chart(self):
        self.canvas.page().runJavaScript("renderSpectrum(" + json.dumps(self.chart_data, allow_nan=False) + ")")

    def chart_loaded(self, ok):
        self.chart_ready = ok
        if ok:
            self.render_chart()
        else:
            self.set_status("Не удалось загрузить графики Plotly", "error")

    def choose_file(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            return
        directory = self.file.parent if self.file else ROOT / "data"
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите файл фильтра", str(directory if directory.is_dir() else Path.home()),
            "Touchstone (*.s2p *.S2P)",
        )
        if not path:
            return
        try:
            geometry, frequency, actual = read_sample(path)
        except (OSError, ValueError) as exc:
            self.set_status(f"Ошибка чтения файла: {exc}", "error")
            return
        self.file = Path(path)
        self.frequency = frequency
        self.actual = actual
        self.set_geometry(geometry)
        self.filename.setText(self.file.name)
        self.filename.setToolTip(str(self.file))
        self.reset_results()
        self.set_status("Файл загружен. Можно рассчитать прогноз или изменить размеры")

    def start(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            return
        model = self.run.currentData()
        if model is None:
            self.set_status("Выберите обученный прогон", "error")
            return
        try:
            geometry = validate_geometry(self.geometry(), check_bounds=True)
            self.output.unlink(missing_ok=True)
        except (OSError, ValueError) as exc:
            self.set_status(str(exc), "error")
            return
        folder, script, _, _ = METHODS[self.method.currentText()]
        self.sidebar_content.setEnabled(False)
        self.calculate.setEnabled(False)
        self.progress.show()
        self.elapsed.clear()
        self.set_status("Выполняется прогноз S-параметров…", "working")
        self.source_badge.setText("Расчёт…")
        self._started_at = perf_counter()
        worker = (["--predict-method", self.method.currentText()] if getattr(sys, "frozen", False)
                  else [str(ROOT / "methods" / folder / "src" / script), "predict"])
        self.process.start(sys.executable, [
            *worker, "--model", str(model), "--geometry", *map(str, geometry),
            "--output", str(self.output),
        ])

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.sidebar_content.setEnabled(True)
            self.calculate.setEnabled(True)
            self.progress.hide()
            self.set_status(self.process.errorString(), "error")

    def finished(self, code, exit_status):
        seconds = perf_counter() - self._started_at
        self.sidebar_content.setEnabled(True)
        self.calculate.setEnabled(True)
        self.progress.hide()
        stderr = bytes(self.process.readAllStandardError()).decode(errors="replace").strip()
        self.process.readAllStandardOutput()
        try:
            if code or exit_status != QProcess.ExitStatus.NormalExit:
                raise ValueError(stderr.splitlines()[-1] if stderr else "Процесс модели остановлен")
            with np.load(self.output, allow_pickle=False) as archive:
                s = archive["s"]
                if s.shape == (1, 2001, 2, 2):
                    s = s[0]
                if s.shape != (len(EXPECTED_F_HZ), 2, 2) or not np.isfinite(s).all():
                    raise ValueError("Некорректная S-матрица модели")
                if not np.allclose(EXPECTED_F_HZ, archive["frequency_hz"], atol=1, rtol=0):
                    raise ValueError("Частотная сетка модели не соответствует набору данных")
            predicted = channels(s)
            actual = channels(self.actual) if self.actual is not None else None
            self.update_metrics(self.frequency if self.frequency is not None else EXPECTED_F_HZ, predicted)
            if actual is not None:
                self.update_comparison(actual, predicted)
            else:
                self.comparison.hide()
            self.draw(EXPECTED_F_HZ, actual, predicted)
            self.source_badge.setText("Прогноз · сравнение с .s2p" if actual is not None else "Прогноз · ручная геометрия")
            self.elapsed.setText(f"{seconds:.2f} с · {self.method.currentText()}")
            self.set_status("Расчёт завершён", "success")
        except (OSError, ValueError, KeyError) as exc:
            self.source_badge.setText("Ошибка расчёта")
            self.set_status(f"Ошибка прогноза: {exc}", "error")

    def update_metrics(self, frequency, predicted):
        db = 20 * np.log10(np.maximum(np.abs(predicted), 1e-12))
        minimum = int(np.argmin(db[:, 0]))
        maximum = int(np.argmax(db[:, 1]))
        self.metric_values["s11"].setText(f"{db[minimum, 0]:.2f} дБ")
        self.metric_values["frequency"].setText(f"{frequency[minimum] / 1e9:.4f} ГГц")
        self.metric_values["s21"].setText(f"{db[maximum, 1]:.2f} дБ")

    def update_comparison(self, actual, predicted):
        score = score_responses(actual[None], predicted[None])
        squared = np.abs(actual - predicted) ** 2
        rows = []
        for i, name in enumerate(CHANNELS):
            rows.append((name, score["by_channel"][name]["magnitude_mae"], np.sqrt(squared[:, i].mean())))
        rows.append(("Все", score["overall"]["magnitude_mae"], np.sqrt(squared.mean())))
        self.errors.setText(
            "<table cellspacing='7' width='100%'><tr><th align='left'>Канал</th><th>MAE |S|</th><th>RMSE S</th></tr>"
            + "".join(
                f"<tr><td>{name}</td><td align='center'><b>{mae:.5f}</b></td><td align='center'>{rmse:.5f}</td></tr>"
                for name, mae, rmse in rows
            ) + "</table>"
        )
        self.errors.setToolTip("MAE по линейным модулям. RMSE по комплексным S-параметрам")
        self.comparison.show()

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
    app.setFont(QFont("Avenir Next", 10))
    window = FilterWindow()
    window.show()
    sys.exit(app.exec())
