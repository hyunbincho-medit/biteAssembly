from dataclasses import replace

import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QLabel

from core.evaluation import Geometry
from core.session import PoseState
from core.transforms import adjust
from visualization.gizmo import Gizmo

from .analysis import Analysis


class Adjustments(Analysis):
    def extra_controls(self, top):
        from .window import button, row

        self.history = []
        self.cursor = -1
        self.undo = button("실행 취소", lambda: self.travel(-1))
        self.redo = button("다시 실행", lambda: self.travel(1))
        top.addWidget(self.undo)
        top.addWidget(self.redo)
        self.shortcut("Ctrl+Z", lambda: self.travel(-1))
        self.shortcut("Ctrl+Y", lambda: self.travel(1))
        group = self.group("03    상악 미세조정")
        self.edit = group.parentWidget()
        self.handle = QCheckBox("3D 기즈모")
        self.handle.setToolTip(
            "화살표는 이동, 원은 회전입니다. Shift로 정밀 조정합니다."
        )
        self.handle.toggled.connect(self.toggle_handles)
        self.handle.toggled.connect(lambda active: self.view.fit() if active else None)
        self.view.changed.connect(self.preview)
        self.view.committed.connect(self.commit)
        original = button("원본", lambda: self.restore_upper(np.eye(4)))
        original.setToolTip(
            "상악만 불러온 위치로 되돌립니다. AI 정렬 결과는 유지됩니다."
        )
        self.reset_ai = button("AI 위치", lambda: self.restore_upper(self.ai))
        row(
            group,
            self.handle,
            None,
            original,
            self.reset_ai,
        )
        self.entries = []
        self.steps = []
        increments = row(group)
        for line, (title, values) in enumerate(
            [("mm", ["0.01", "0.05", "0.1", "1"]), ("°", ["0.1", "0.5", "1", "5"])]
        ):
            step = QComboBox()
            step.addItems([v + " " + title for v in values])
            increments.addWidget(QLabel("이동 간격" if line == 0 else "회전 간격"))
            increments.addWidget(step, 1)
            step.setCurrentIndex(2 if line == 0 else 1)
            self.steps.append(step)
            boxes = []
            for axis in "XYZ":
                spin = QDoubleSpinBox()
                spin.setPrefix(axis + " ")
                spin.setDecimals(2 if line == 0 else 1)
                spin.setRange(-500, 500)
                spin.setSingleStep(float(values[step.currentIndex()]))
                spin.setMinimumWidth(65)
                spin.setKeyboardTracking(False)
                spin.valueChanged.connect(self.numeric_preview)
                boxes.append(spin)
            step.currentIndexChanged.connect(
                lambda i, b=boxes, v=values: [s.setSingleStep(float(v[i])) for s in b]
            )
            self.entries.extend(boxes)
            unit = QLabel(title)
            unit.setFixedWidth(26)
            h = row(group, unit, *boxes)
            h.setSpacing(3)
        self.apply_button = button("수치 적용", self.apply_numeric)
        row(group, button("입력 지우기", self.clear_numeric), self.apply_button)
        self.analysis_controls()

    def reset_session(self):
        self.coordinate_histories = {}
        self.load_coordinate_history()

    def switch_coordinate_history(self):
        # AI, GT and manual pose matrices are relative to the selected input frame.
        self.coordinate_histories[self.history_frame] = (self.history, self.cursor)
        self.load_coordinate_history()

    def load_coordinate_history(self):
        self.history_frame = self.apply_xform.isChecked()
        self.history, self.cursor = self.coordinate_histories.pop(
            self.history_frame, ([], -1)
        )
        self.random_panel.overlay.setChecked(False)
        self.random_panel.summary.hide()
        if self.view.gizmo:
            self.view.gizmo.remove()
            self.view.gizmo = None
        if self.meshes[0]:
            v, _ = self.meshes[0].pair()
            self.view.gizmo = Gizmo(
                self.view, v.mean(0), np.ptp(v, axis=0).max() * 0.66
            )
        if all(self.meshes):
            self.geometry = Geometry.from_points(v)
            self.centers = np.array(
                [self.geometry.center, self.meshes[1].pair()[0].mean(0)]
            )
        if self.history:
            self.travel(0)
        else:
            self.record(PoseState())

    def toggle_handles(self):
        g = self.view.gizmo
        if g:
            g.enabled = self.handle.isChecked() and not self.busy and not self.pending()
            g.show(g.enabled and self.shows[0].isChecked())
            self.view.draw()

    def pending(self):
        return any(s.value() for s in self.entries)

    def clear_numeric(self):
        for s in self.entries:
            s.blockSignals(True)
            s.setValue(0)
            s.blockSignals(False)
        self.preview(self.pose)
        self.refresh()
        self.schedule_map()

    def numeric_preview(self):
        if not self.view.gizmo:
            return
        delta = np.array([s.value() for s in self.entries])
        center = self.pose[:3, :3] @ self.view.gizmo.center + self.pose[:3, 3]
        self.preview(adjust(self.pose, center, delta[:3], delta[3:]))
        self.refresh()

    def apply_numeric(self):
        if self.pending():
            self.commit(self.view.matrix)

    def preview(self, t):
        self.view.clear_map()
        self.view.pose(t, self.state.lower)

    @property
    def pose(self):
        return self.state.upper

    @property
    def ai(self):
        return self.state.ai

    def show_reference(self):
        visible = (
            self.random_panel.overlay.isChecked() and self.state.reference is not None
        )
        self.view.reference(self.state.target() if visible else None)

    def restore_original(self):
        self.record(PoseState(), fit=True)

    def restore_upper(self, pose: np.ndarray) -> None:
        self.commit(pose)
        self.view.fit()

    def commit(self, t):
        if not np.array_equal(t, self.pose):
            self.record(replace(self.state, upper=t.copy()))
        else:
            self.clear_numeric()

    def record(self, state: PoseState, fit: bool = False):
        self.history[self.cursor + 1 :] = [state]
        self.cursor += 1
        self.travel(0)
        if fit:
            self.view.fit()

    def travel(self, n):
        if (n and self.busy) or not 0 <= self.cursor + n < len(self.history):
            return
        self.cursor += n
        previous = self.state
        self.state = self.history[self.cursor]
        if previous.reference is not self.state.reference:
            self.random_panel.summary.hide()
        self.random_panel.sync(self.state)
        self.show_reference()
        self.clear_numeric()
        if n and (previous.trial is not self.state.trial or previous.ai is not self.ai):
            self.view.fit()

    def edit_state(self):
        ready = not self.busy and all(self.meshes) and not self.pending()
        self.save.setEnabled(ready)
        self.map_box.setEnabled(ready)
        self.edit.setEnabled(not self.busy and self.meshes[0] is not None)
        self.undo.setEnabled(not self.busy and self.cursor > 0)
        self.redo.setEnabled(not self.busy and self.cursor + 1 < len(self.history))
        self.reset_ai.setEnabled(self.ai is not None)
        self.apply_button.setEnabled(self.pending())
        self.toggle_handles()
