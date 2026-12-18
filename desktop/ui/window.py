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

from core.session import PoseState
from mesh_io import Mesh, load
from visualization.viewer import VIEWS, Viewer

from .adjustments import Adjustments
from .random_panel import add_panel
from .style import STYLE

JAWS = ("상악   Maxilla", "하악   Mandible")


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


class MainWindow(Adjustments, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bite Alignment 1.1.1    |    연구용")
        self.resize(1400, 900)
        self.setMinimumSize(960, 660)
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
        brand = QLabel("Bite Alignment")
        brand.setObjectName("brand")
        top.addWidget(brand)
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
        scroll.setFixedWidth(410)
        side = QWidget()
        side.setObjectName("side")
        scroll.setWidget(side)
        h.addWidget(scroll)
        self.stack = QVBoxLayout(side)
        self.stack.setSpacing(9)
        self.stack.setContentsMargins(14, 12, 14, 16)
        self.opens, self.shows, self.alphas, self.info = [], [], [], []
        scans = self.group("01    스캔 데이터")
        self.apply_xform = QCheckBox("meditMesh XFORM 적용")
        self.apply_xform.setChecked(True)
        self.apply_xform.setToolTip(
            "상·하악의 저장된 위치를 적용합니다. 해제하면 파일의 원본 좌표를 사용합니다."
        )
        self.apply_xform.toggled.connect(self.switch_xform)
        scans.addWidget(self.apply_xform)
        for i, name in enumerate(JAWS):
            show = QCheckBox(name)
            show.setChecked(True)
            show.setStyleSheet(
                "color:" + ("#f6dcad" if i == 0 else "#88c5ff") + ";font-weight:bold"
            )
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(100)
            percent = QLabel("100%")
            percent.setMinimumWidth(43)
            row(scans, show, slider, percent)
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

    def switch_xform(self, enabled: bool) -> None:
        changed = [
            (i, m)
            for i, m in enumerate(self.meshes)
            if m is not None and m.is_meditmesh and m.stored != enabled
        ]
        if not changed:
            return
        self.view.clear_map()
        for i, mesh in changed:
            mesh.stored = enabled
            self.view.set_mesh(i, mesh)
            self.display(i)
        self.switch_coordinate_history()
        self.view.fit()
        mode = "저장된 위치(XFORM)" if enabled else "원본 좌표"
        self.statusBar().showMessage(f"meditMesh 기준 좌표  ·  {mode}")

    def loaded(self, meshes):
        for i, m in meshes:
            if m.is_meditmesh:
                m.stored = self.apply_xform.isChecked()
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
        self.view.clear_map()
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
        self.statusBar().showMessage("스캔을 불러왔습니다.")

    def error(self, message):
        self.statusBar().showMessage("작업을 완료하지 못했습니다.")
        QMessageBox.warning(self, "Bite Alignment", message)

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
        self.view.Finalize()
        e.accept()

    def controls(self, top):
        from PySide6.QtWidgets import QComboBox

        self.random_panel = add_panel(self)
        self.engine = None
        self.cancelled = False
        self.align_group = self.group("02    AI 교합 정렬")
        self.device = QComboBox()
        self.device.addItems(["자동  ·  CUDA 우선", "CPU"])
        self.align_button = button("AI 자동 정렬", self.align)
        self.align_button.setObjectName("primary")
        self.cancel = button("취소", self.cancel_align)
        self.cancel.hide()
        self.statusBar().addPermanentWidget(self.cancel)
        row(self.align_group, self.device, self.align_button)
        self.extra_controls(top)

    def cancel_align(self):
        self.cancelled = True
        self.cancel.setEnabled(False)
        self.statusBar().showMessage("작업을 취소하고 있습니다.")

    def align(self):
        if self.busy or not all(self.meshes):
            return
        upper, lower = self.meshes
        state = self.state
        self.start_inference(
            lambda engine, report: state.infer(engine, upper, lower, report),
            self.aligned,
        )

    def start_inference(self, compute, callback):
        mode = "auto" if self.device.currentIndex() == 0 else "cpu"
        self.cancelled = False
        self.cancel.show()
        self.cancel.setEnabled(True)

        def run(job):
            from inference.engine import Cancelled, Engine

            def report(p, label):
                if self.cancelled:
                    raise Cancelled()
                job.progress.emit(p, label)

            try:
                if self.engine is None or self.mode != mode:
                    self.engine = Engine(mode)
                    self.mode = mode
                return compute(self.engine, report)
            except Cancelled:
                return None

        self.start("GARF 모델 준비 중", run, callback)

    def aligned(self, result):
        if result is None or self.cancelled:
            self.statusBar().showMessage("정렬을 취소했습니다. 기존 위치를 유지합니다.")
            return
        self.record(result, fit=True)
        self.statusBar().showMessage(
            f"AI 정렬 완료  ·  {self.engine.device.upper()}  ·  {result.seconds:.2f}초  ·  접촉 상태를 확인하세요."
        )

    def refresh(self):
        self.align_button.setEnabled(
            not self.busy and all(self.meshes) and not self.pending()
        )
        self.device.setEnabled(not self.busy)
        self.apply_xform.setEnabled(not self.busy and not self.pending())
        if not self.busy:
            self.cancel.hide()
        for b in self.opens:
            b.setEnabled(not self.busy)

        self.random_panel.setEnabled(self.align_button.isEnabled())
        self.edit_state()
