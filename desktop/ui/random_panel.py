from pathlib import Path
from secrets import randbelow

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.evaluation import batch_row, save_batch
from core.random_transform import PRESETS, Settings
from core.session import PoseState

MAX_SEED = 2**31 - 1


class RandomPanel(QWidget):
    def __init__(self, window):
        from .window import button, row

        super().__init__()
        self.host = window
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.upper = QCheckBox("상악")
        self.lower = QCheckBox("하악")
        self.joint = QCheckBox("동일 변환")
        self.joint.setToolTip(
            "두 턱의 중심 사이에서 함께 회전하고 이동해 교합을 유지합니다."
        )
        for box in (self.upper, self.lower):
            box.setChecked(True)
            box.toggled.connect(self.selection)
        row(layout, self.upper, self.lower, None, self.joint)
        self.preset = QComboBox()
        self.preset.addItems(["Custom", *PRESETS])
        self.recenter = QCheckBox("원점 중심화")
        self.recenter.setToolTip("회전 중심을 원점으로 옮긴 뒤 이동량을 적용합니다.")
        row(layout, self.preset, None, self.recenter)
        self.rotation = QComboBox()
        self.rotation.addItems(["전체 회전", "제한 회전", "회전 없음"])
        self.angle = QDoubleSpinBox()
        self.angle.setRange(0, 180)
        self.angle.setValue(180)
        self.angle.setSuffix(" °")
        self.angle.setPrefix("최대 ")
        self.angle.setEnabled(False)
        row(layout, self.rotation, self.angle)
        layout.addWidget(QLabel("축별 최대 이동  ·  ± mm"))
        self.axes = []
        for axis in "XYZ":
            box = QDoubleSpinBox()
            box.setRange(0, 500)
            box.setValue(10)
            box.setPrefix(axis + " ")
            box.setMinimumWidth(65)
            self.axes.append(box)
        row(layout, *self.axes).setSpacing(3)
        self.preset.currentTextChanged.connect(self.choose)
        self.updating = False
        for box in [self.angle, *self.axes]:
            box.valueChanged.connect(self.custom)
        self.rotation.currentIndexChanged.connect(self.custom)
        self.recenter.toggled.connect(self.custom)
        self.fixed = QCheckBox("시드 고정")
        self.seed = QSpinBox()
        self.seed.setRange(0, MAX_SEED)
        self.seed.setEnabled(False)
        self.fixed.toggled.connect(self.seed.setEnabled)
        row(layout, self.fixed, self.seed)
        self.last = QLabel()
        self.last.setWordWrap(True)
        self.last.setObjectName("muted")
        layout.addWidget(self.last)
        self.apply = button("무작위 적용 / 재생성", self.randomize)
        row(layout, self.apply, button("원본 복원", window.restore_original))
        self.mark = button("현재 교합을 GT로 지정", self.mark_reference)
        self.mark.setToolTip(
            "올바르게 맞물린 상·하악만 기준으로 지정하세요. 새 변환의 시작 자세가 됩니다."
        )
        self.restore = button(
            "GT 복원", lambda: window.record(window.state.restore_reference(), fit=True)
        )
        row(layout, self.mark, self.restore)
        self.overlay = QCheckBox("기준 상악 겹쳐 보기")
        self.overlay.setStyleSheet("color:#65e3b0")
        self.overlay.toggled.connect(window.show_reference)
        layout.addWidget(self.overlay)
        self.metrics = QLabel()
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        self.count = QSpinBox()
        self.count.setRange(1, 100)
        self.count.setValue(10)
        self.count.setSuffix(" 회")
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.01, 500)
        self.threshold.setValue(2)
        self.threshold.setPrefix("RMSE < ")
        self.threshold.setSuffix(" mm")
        row(layout, self.count, self.threshold)
        self.batch = button("반복 AI 평가 및 CSV 저장", self.start_batch)
        layout.addWidget(self.batch)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.summary.hide()

    def selection(self):
        both = self.upper.isChecked() and self.lower.isChecked()
        if not both:
            self.joint.setChecked(False)
        self.joint.setEnabled(both and self.preset.currentText() != "GARF Training")
        selected = self.upper.isChecked() or self.lower.isChecked()
        self.apply.setEnabled(selected)
        self.batch.setEnabled(selected and self.host.state.reference is not None)

    def custom(self):
        self.angle.setEnabled(self.rotation.currentIndex() == 1)
        if not self.updating:
            self.preset.setCurrentIndex(0)

    def choose(self, name):
        if name in PRESETS:
            self.updating = True
            mode, angle, limit = PRESETS[name]
            self.rotation.setCurrentIndex(int(mode == "limited"))
            self.angle.setValue(angle)
            for box in self.axes:
                box.setValue(limit)
            self.recenter.setChecked(name == "GARF Training")
            if name == "GARF Training":
                self.joint.setChecked(False)
            self.updating = False
        self.selection()

    def settings(self) -> Settings:
        return Settings(
            rotation=("full", "limited", "none")[self.rotation.currentIndex()],
            degrees=self.angle.value(),
            limits=tuple(box.value() for box in self.axes),
            upper=self.upper.isChecked(),
            lower=self.lower.isChecked(),
            joint=self.joint.isChecked(),
            recenter=self.recenter.isChecked(),
        )

    def next_seed(self) -> int:
        if not self.fixed.isChecked():
            self.seed.setValue(randbelow(MAX_SEED + 1))
        return self.seed.value()

    def mark_reference(self):
        self.host.record(self.host.state.mark_reference())
        self.host.statusBar().showMessage(
            "현재 두 턱의 위치를 평가 기준으로 지정했습니다."
        )

    def randomize(self):
        w = self.host
        state = w.state.randomize(self.settings(), self.next_seed(), w.centers)
        w.record(state, fit=True)
        w.statusBar().showMessage(f"무작위 변환 완료  ·  시드 {state.trial.seed}")

    def sync(self, state: PoseState):
        self.selection()
        gt = state.reference is not None
        for widget in (self.overlay, self.restore, self.count, self.threshold):
            widget.setEnabled(gt)
        baseline = "GT" if gt else "원본"
        seed = f"  ·  적용 시드 {state.trial.seed}" if state.trial else ""
        self.last.setText(f"재생성 기준  {baseline}{seed}")
        if not gt:
            self.metrics.setText(
                "올바른 교합을 GT로 지정하면 오차와 반복 평가가 활성화됩니다."
            )
            return
        target = state.target()
        lines = ["회전 오차  /  중심 오차  /  RMSE"]
        for label, pose in (("현재", state.upper), ("AI", state.ai)):
            if pose is not None:
                values = self.host.geometry.errors(pose, target)
                lines.append(
                    f"{label}  {values['rotation_deg']:.2f}°  /  {values['center_mm']:.3f} mm  /  {values['rmse_mm']:.3f} mm"
                )
        if state.seconds is not None:
            lines.append(f"AI 정렬 {state.seconds:.2f}초")
        self.metrics.setText("\n".join(lines))

    def start_batch(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "반복 평가 결과 저장", "BiteEvaluation.csv", "CSV (*.csv)"
        )
        if path:
            self.run_batch(Path(path))

    def run_batch(self, path: Path):
        w = self.host
        settings, seed = self.settings(), self.next_seed()
        count, threshold = self.count.value(), self.threshold.value()
        state, centers, geometry = w.state, w.centers, w.geometry
        upper, lower = w.meshes
        self.summary.hide()

        def evaluate(engine, report):
            rows = []
            for i in range(count):

                def progress(percent, label, index=i):
                    report(
                        (100 * index + percent) // count,
                        f"{index + 1}/{count}  ·  {label}",
                    )

                progress(0, "무작위 변환")
                trial = state.randomize(settings, (seed + i) % (MAX_SEED + 1), centers)
                result = trial.infer(engine, upper, lower, progress)
                rows.append(batch_row(result, geometry, threshold, engine.device))
            report(100, "평가 저장 중")
            return save_batch(path, rows)

        w.start_inference(evaluate, self.batch_finished)

    def batch_finished(self, text):
        if text is None:
            self.host.statusBar().showMessage("반복 평가를 취소했습니다.")
        else:
            self.summary.setText(text)
            self.summary.show()
            self.host.statusBar().showMessage("반복 평가 완료  ·  CSV 저장됨")


def add_panel(window):
    toggle = QPushButton("▸   무작위 변환 및 GT 평가")
    toggle.setCheckable(True)
    window.stack.addWidget(toggle)
    panel = RandomPanel(window)
    window.stack.addWidget(panel)
    panel.hide()
    toggle.toggled.connect(panel.setVisible)
    toggle.toggled.connect(
        lambda on: toggle.setText(("▾" if on else "▸") + "   무작위 변환 및 GT 평가")
    )
    return panel
