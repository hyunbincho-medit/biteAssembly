import sys
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import refinement
from core.session import PoseState
from mesh_io import Mesh, load
from version import APP_NAME, VERSION
from visualization.viewer import VIEWS, Viewer

from .compare import ComparePanel
from .history import History
from .random_panel import add_panel
from .style import JAW_SWATCH, STYLE

JAWS = ("상악   Maxilla", "하악   Mandible")
DEVICES = (("자동  ·  CUDA 우선", "auto"), ("CUDA", "cuda"), ("CPU", "cpu"))


class Job(QThread):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, fn, parent):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self))
        except Exception as exc:  # noqa: BLE001 - worker errors are reported to the GUI
            if sys.stderr is not None:
                traceback.print_exc()
            self.failed.emit(str(exc) or type(exc).__name__)


class Preload(QThread):
    """Loads the model (and warms CUDA) in the background. The engine lock serializes
    this with alignment jobs, so the user may start aligning at any time."""

    ready = Signal(object, str)

    def __init__(self, engine, parent):
        super().__init__(parent)
        self.engine = engine

    def run(self):
        try:
            self.engine.prepare()
            self.ready.emit(self.engine, "")
        except Exception as exc:  # noqa: BLE001 - reported in the model status line
            self.ready.emit(self.engine, str(exc) or type(exc).__name__)


class DropButton(QPushButton):
    dropped = Signal(object)

    def __init__(self):
        super().__init__("파일 선택  ·  여기로 끌어 놓기")
        self.setAcceptDrops(True)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.dropped.emit(
            [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        )
        e.acceptProposedAction()


def button(label, fn):
    b = QPushButton(label)
    b.clicked.connect(lambda checked=False: fn())
    return b


def row(layout, *items):
    h = QHBoxLayout()
    layout.addLayout(h)
    for item in items:
        if item is None:
            h.addStretch()
        else:
            h.addWidget(item)
    return h


class MainWindow(History, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {VERSION}    |    연구용")
        self.resize(1440, 920)
        self.setMinimumSize(960, 560)  # fits 1080p screens up to 175 % scaling
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)
        self.meshes: list[Mesh | None] = [None, None]
        self.jobs = set()
        self.busy = False
        self.state = PoseState()
        base = QWidget()
        self.setCentralWidget(base)
        layout = QVBoxLayout(base)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QWidget()
        header.setObjectName("header")
        layout.addWidget(header)
        top = QHBoxLayout(header)
        top.setContentsMargins(10, 6, 10, 6)
        brand = QLabel(APP_NAME)
        brand.setObjectName("brand")
        top.addWidget(brand)
        badge = QLabel(f"RESEARCH  ·  v{VERSION}")
        badge.setObjectName("badge")
        top.addWidget(badge)
        top.addStretch()
        h = QHBoxLayout()
        h.setSpacing(0)
        layout.addLayout(h, 1)
        self.view = Viewer(base)
        h.addWidget(self.view, 1)
        for name in VIEWS:
            top.addWidget(button(name, lambda n=name: self.view.fit(n)))
        top.addWidget(button("전체 보기  F", self.view.fit))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(436)
        side = QWidget()
        side.setObjectName("side")
        scroll.setWidget(side)
        h.addWidget(scroll)
        self.stack = QVBoxLayout(side)
        self.stack.setSpacing(9)
        self.stack.setContentsMargins(14, 12, 14, 16)
        self.opens, self.shows, self.alphas, self.info = [], [], [], []
        scans = self.group("01    스캔 데이터")
        self.use_gt = QCheckBox("불러온 위치를 GT로 인식")
        self.use_gt.setChecked(True)
        self.use_gt.setToolTip(
            "두 턱을 불러온 위치를 정답 교합(GT)으로 사용합니다. "
            "meditMesh는 파일에 저장된 위치(XFORM)를 적용한 위치입니다."
        )
        self.use_gt.toggled.connect(self.toggle_gt)
        scans.addWidget(self.use_gt)
        for i, name in enumerate(JAWS):
            show = QCheckBox(name)
            show.setChecked(True)
            show.setStyleSheet("font-weight:bold")
            swatch = QLabel()
            swatch.setFixedSize(14, 14)
            swatch.setToolTip("3D 화면의 턱 색상")
            swatch.setStyleSheet(
                f"background:{JAW_SWATCH[i]}; border:1px solid #8C9AB0; border-radius:3px"
            )
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(100)
            percent = QLabel("100%")
            percent.setMinimumWidth(43)
            row(scans, swatch, show, slider, percent)
            show.toggled.connect(lambda _, j=i: self.display(j))
            slider.valueChanged.connect(
                lambda v, j=i, l=percent: (l.setText(f"{v}%"), self.display(j))
            )
            b = DropButton()
            b.clicked.connect(lambda _, j=i: self.open_file(j))
            b.dropped.connect(lambda paths, j=i: self.drop(paths, j))
            scans.addWidget(b)
            info = QLabel("파일을 추가하세요")
            info.setObjectName("muted")
            scans.addWidget(info)
            self.info.append(info)
            self.opens.append(b)
            self.shows.append(show)
            self.alphas.append(slider)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedSize(160, 6)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(QLabel("  RESEARCH   /   mm   "))
        self.statusBar().showMessage("STL, PLY 또는 meditMesh 파일을 불러오세요.")
        self.shortcut("F", self.view.fit)
        self.shortcut("1", self.shows[0].toggle)
        self.shortcut("2", self.shows[1].toggle)
        self.shortcut("3", lambda: [s.setChecked(True) for s in self.shows])
        self.controls(top)
        self.stack.addStretch()
        self.refresh()

    def group(self, title):
        box = QGroupBox(title)
        self.stack.addWidget(box)
        return QVBoxLayout(box)

    def shortcut(self, key, fn):
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.activated.connect(fn)

    def display(self, i):
        self.view.visibility(
            i, self.shows[i].isChecked(), self.alphas[i].value() / 100.0
        )

    def dragEnterEvent(self, e):
        if not self.busy and e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.drop(
            [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        )
        e.acceptProposedAction()

    def drop(self, paths, index=None):
        if self.busy or not paths:
            return
        if len(paths) > 2:
            self.error("상악과 하악 파일을 한 개씩 선택하세요.")
            return
        if index is None:
            choice, ok = QInputDialog.getItem(
                self, "스캔 지정", paths[0].name, JAWS, 0, False
            )
            if not ok:
                return
            index = JAWS.index(choice)
        jobs = [(index, paths[0])]
        if len(paths) == 2:
            jobs.append((1 - index, paths[1]))
        self.start(
            "메시 읽기 및 검사",
            lambda job: [(j, load(p)) for j, p in jobs],
            self.loaded,
        )

    def open_file(self, i):
        path, _ = QFileDialog.getOpenFileName(
            self, JAWS[i], "", "3D 스캔 (*.stl *.ply *.meditMesh *.meditmesh)"
        )
        if path:
            self.drop([Path(path)], i)

    def loaded(self, meshes):
        for i, m in meshes:
            if m.is_meditmesh:
                m.stored = True  # meditMesh always uses its stored position (XFORM)
            size = np.ptp(m.vertices, axis=0).max()
            if size < 10 or size > 200:
                scale, ok = QInputDialog.getDouble(
                    self,
                    JAWS[i],
                    f"최대 폭 {size:.4g} · mm로 변환할 배율",
                    1,
                    0.000001,
                    1000000,
                    6,
                )
                if not ok:
                    return
                m.scale = scale
            if m.warnings:
                QMessageBox.warning(self, JAWS[i], "\n".join(m.warnings))
        for i, m in meshes:
            self.meshes[i] = m
            self.view.set_mesh(i, m)
            self.shows[i].setChecked(True)
            self.alphas[i].setValue(100)
            self.display(i)
            self.opens[i].setText(
                self.fontMetrics().elidedText(
                    m.path.name, Qt.TextElideMode.ElideMiddle, 270
                )
            )
            self.opens[i].setToolTip(str(m.path))
            self.info[i].setText(
                f"{len(m.faces):,} faces   ·   {np.ptp(m.vertices, axis=0).max() * m.scale:.1f} mm"
            )
        self.reset_session()
        self.view.fit()
        self.statusBar().showMessage(
            "스캔을 불러왔습니다."
            + ("  불러온 위치를 GT로 사용합니다." if self.state.reference else "")
        )

    def error(self, message):
        self.statusBar().showMessage("작업을 완료하지 못했습니다.")
        QMessageBox.warning(self, APP_NAME, message)

    def start(self, label, fn, callback):
        if self.busy:
            return
        self.busy = True
        self.statusBar().showMessage(label)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.refresh()
        job = Job(fn, self)
        self.jobs.add(job)
        job.progress.connect(self.on_progress)
        job.done.connect(callback)
        job.failed.connect(self.error)
        job.finished.connect(self.finished)
        job.start()

    def on_progress(self, value, label):
        self.progress.setRange(0, 100)
        self.progress.setValue(value)
        self.statusBar().showMessage(label)

    def finished(self):
        job = self.sender()
        self.jobs.discard(job)
        job.deleteLater()
        self.progress.hide()
        self.busy = False
        self.refresh()

    def closeEvent(self, e):
        if self.jobs:
            self.statusBar().showMessage("진행 중인 작업이 끝난 후 종료하세요.")
            e.ignore()
            return
        for thread in list(self.preloads):
            thread.wait()
        self.view.Finalize()
        e.accept()

    def controls(self, top):
        from PySide6.QtWidgets import QComboBox

        self.random_panel = add_panel(self)
        self.engine = None
        self.mode = None
        self.preloads = set()
        self.cancelled = False
        self.align_group = self.group("02    AI 교합 정렬")
        self.device = QComboBox()
        for label, _ in DEVICES:
            self.device.addItem(label)
        self.device.setToolTip(
            "자동은 CUDA를 우선 사용하고 GPU 실행에 실패하면 CPU로 다시 계산합니다."
        )
        self.device.currentIndexChanged.connect(self.device_changed)
        self.align_button = button("AI 자동 정렬", self.align)
        self.align_button.setObjectName("primary")
        self.cancel = button("취소", self.cancel_align)
        self.cancel.hide()
        self.statusBar().addPermanentWidget(self.cancel)
        row(self.align_group, self.device, self.align_button)
        method = refinement.METHODS[refinement.DEFAULT]
        self.refine = QCheckBox(f"정밀 보정  ·  {method.name}")
        self.refine.setChecked(True)
        self.refine.setToolTip(
            "AI 결과에서 상악만 움직여 접촉을 맞춥니다. 실패하면 AI 결과를 유지합니다."
        )
        self.refine_button = button("AI 결과 보정", self.refine_existing)
        self.refine_button.setToolTip(
            "저장된 AI 결과에 보정만 실행합니다. 모델은 다시 실행하지 않습니다."
        )
        row(self.align_group, self.refine, None, self.refine_button)
        self.model_status = QLabel()
        self.model_status.setObjectName("muted")
        self.model_status.setWordWrap(True)
        self.align_group.addWidget(self.model_status)
        self.compare = ComparePanel(self.choose)
        self.align_group.addWidget(self.compare)
        self.history_controls(top)
        self.show_model_status()

    # ------------------------------------------------------------------ model
    def device_mode(self) -> str:
        return DEVICES[self.device.currentIndex()][1]

    def engine_for(self, mode: str):
        from inference.garf_ts import Engine

        if self.engine is None or self.mode != mode:
            self.engine = Engine(mode)
            self.mode = mode
        return self.engine

    def device_changed(self):
        self.show_model_status()

    def preload(self):
        """Prepare the model for the selected device without blocking the window."""
        engine = self.engine_for(self.device_mode())
        thread = Preload(engine, self)
        self.preloads.add(thread)
        thread.ready.connect(self.preloaded)
        thread.finished.connect(lambda t=thread: self.preloads.discard(t))
        self.model_status.setText("모델 준비 중  ·  창은 계속 사용할 수 있습니다.")
        thread.start()

    def preloaded(self, engine, error):
        if engine is not self.engine:
            return
        if error:
            self.model_status.setText(f"모델 준비 실패  ·  {error}")
        else:
            self.show_model_status()

    def show_model_status(self):
        from inference.garf_ts import INFO

        e = self.engine if self.mode == self.device_mode() else None
        text = f"모델 {INFO['file']}  ·  {INFO['sha256'][:8]}  ·  T-015-E006"
        if getattr(e, "module", None) is not None:
            text += f"\n실행 장치  {e.device_name()}  ·  로드 {e.load_seconds:.1f} s"
            if e.warmup_seconds:
                text += f"  ·  예열 {e.warmup_seconds:.1f} s"
            if e.fallback:
                text += "  ·  GPU 실패로 CPU 사용"
        else:
            text += "\n실행 장치  첫 정렬 때 결정"
        self.model_status.setText(text)

    # -------------------------------------------------------------- alignment
    def cancel_align(self):
        self.cancelled = True
        self.cancel.setEnabled(False)
        self.statusBar().showMessage(
            "작업을 취소하고 있습니다. 진행 중인 모델 계산이 끝나면 중단합니다."
        )

    def method(self) -> str | None:
        return refinement.DEFAULT if self.refine.isChecked() else None

    def align(self):
        if self.busy or not all(self.meshes):
            return
        upper, lower = self.meshes
        state = self.state
        method = self.method()
        self.start_inference(
            lambda engine, report: state.infer(engine, upper, lower, report, method),
            self.aligned,
        )

    def start_inference(self, compute, callback):
        engine = self.engine_for(self.device_mode())
        self.cancelled = False
        self.cancel.show()
        self.cancel.setEnabled(True)

        def run(job):
            from inference.garf_ts import Cancelled

            def report(p, label):
                if self.cancelled:
                    raise Cancelled()
                job.progress.emit(p, label)

            try:
                return compute(engine, report)
            except Cancelled:
                return None

        self.start("GARF 모델 준비 중", run, callback)

    def aligned(self, result):
        if result is None or self.cancelled:
            self.show_model_status()
            self.statusBar().showMessage("정렬을 취소했습니다. 기존 위치를 유지합니다.")
            return
        self.record(result, fit=True)
        self.show_model_status()
        r = result.refinement
        note = {
            "ok": "보정 결과 표시",
            "off": "보정 OFF · AI 결과 표시",
            "unchanged": "보정 변화 없음 · AI 결과 표시",
        }.get(r.status, "보정 실패 · AI 결과 유지")
        self.statusBar().showMessage(
            f"AI 정렬 완료  ·  {result.run.device.upper()}  ·  {result.seconds:.2f}초  ·  {note}  ·  접촉 상태를 확인하세요."
        )

    def refine_existing(self):
        if self.busy or self.state.ai is None or not all(self.meshes):
            return
        from core.pipeline import refine_only

        upper, lower = self.meshes
        state = self.state
        name = refinement.DEFAULT

        def run(job):
            return state.with_refinement(
                *refine_only(upper, lower, state.ai, state.lower, name)
            )

        self.start("AI 결과 정밀 보정 중", run, self.refined)

    def refined(self, state):
        self.record(state)
        r = state.refinement
        self.statusBar().showMessage(
            "보정 완료  ·  보정 결과 표시" if r.status == "ok" else r.reason
        )

    def choose(self, choice: str):
        if self.busy or self.state.result(choice) is None:
            self.compare.update_state(
                self.state, self.geometry_or_none(), not self.busy
            )
            return
        if choice != self.state.choice or not np.array_equal(
            self.state.upper, self.state.result(choice)
        ):
            self.record(self.state.select(choice))
        self.statusBar().showMessage(
            {
                "input": "AI 입력 자세",
                "ai": "AI 결과",
                "refined": "보정 결과",
                "gt": "GT 위치",
            }[choice]
            + " 표시  ·  모델을 다시 실행하지 않았습니다."
        )

    def geometry_or_none(self):
        return getattr(self, "geometry", None)

    def refresh(self):
        self.align_button.setEnabled(not self.busy and all(self.meshes))
        self.device.setEnabled(not self.busy)
        self.refine.setEnabled(not self.busy)
        self.refine_button.setEnabled(
            not self.busy
            and self.state.ai is not None
            and (self.state.refinement is None or self.state.refinement.status != "ok")
        )
        if not self.busy:
            self.cancel.hide()
        for b in self.opens:
            b.setEnabled(not self.busy)

        self.random_panel.setEnabled(self.align_button.isEnabled())
        self.compare.update_state(self.state, self.geometry_or_none(), not self.busy)
        self.edit_state()
