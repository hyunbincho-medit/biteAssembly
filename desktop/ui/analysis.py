from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QMessageBox,
)

from mesh_io.exporter import export_files
from visualization.geometry import distance


class Analysis:
    def analysis_controls(self):
        from .window import button, row

        group = self.group("04    교합 분석")
        self.map_box = group.parentWidget()
        self.contact = QCheckBox("표면 거리")
        self.contact.setToolTip("절대 거리입니다. 관통 깊이는 표시하지 않습니다.")
        self.side = QComboBox()
        self.side.addItems(["상악에 표시", "하악에 표시"])
        row(group, self.contact, None, self.side)
        self.limits = []
        for title, value in [("최소 ", 0), ("최대 ", 1)]:
            box = QDoubleSpinBox()
            box.setRange(0, 100)
            box.setValue(value)
            box.setSingleStep(0.05)
            box.setPrefix(title)
            box.setSuffix(" mm")
            self.limits.append(box)
            box.valueChanged.connect(self.schedule_map)
        row(group, *self.limits)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.compute_map)
        self.contact.toggled.connect(self.schedule_map)
        self.side.currentIndexChanged.connect(self.schedule_map)
        self.format = QComboBox()
        self.format.addItems(["STL", "PLY"])
        self.save = button("결과 저장   Ctrl+S", self.export)
        self.shortcut("Ctrl+S", self.export)
        row(self.stack, self.format, self.save)

    def schedule_map(self):
        self.timer.stop()
        self.view.clear_map()
        self.view.draw()
        if self.contact.isChecked() and all(self.meshes) and not self.pending():
            self.timer.start(180)

    def compute_map(self):
        if self.busy or (self.view.gizmo and self.view.gizmo.drag):
            self.timer.start(180)
            return
        if self.pending() or not self.contact.isChecked():
            return
        low, high = [box.value() for box in self.limits]
        if low >= high:
            self.statusBar().showMessage("최대 거리를 최소 거리보다 크게 지정하세요.")
            return
        index = self.side.currentIndex()
        upper, lower = self.meshes
        pose = self.pose.copy()

        def run(job):
            points = [upper.points(pose @ upper.initial), lower.points(lower.initial)]
            return distance(
                points[index], points[1 - index], [lower, upper][index].faces
            )

        self.start("상대 메시 표면까지 거리 계산 중", run, self.map_ready)

    def map_ready(self, values):
        self.view.color(
            self.side.currentIndex(), values, *[b.value() for b in self.limits]
        )
        self.statusBar().showMessage(
            "절대 표면 거리  ·  관통 여부 및 깊이는 표시하지 않습니다."
        )

    def export(self):
        if not self.save.isEnabled():
            return
        folder = QFileDialog.getExistingDirectory(self, "결과 폴더를 만들 위치 선택")
        if folder:
            self.save_to(Path(folder))

    def save_to(self, directory: Path):
        upper, lower = self.meshes
        args = (
            directory,
            self.format.currentText().lower(),
            lower,
            upper,
            self.pose,
            self.ai,
        )
        self.start("정렬 결과 저장 중", lambda job: export_files(*args), self.saved)

    def saved(self, path):
        self.statusBar().showMessage("결과 저장 완료")
        QMessageBox.information(self, "저장 완료", str(path))
