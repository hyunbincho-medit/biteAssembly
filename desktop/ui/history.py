"""Pose history (undo/redo) and the GT taken from the loaded positions."""

import numpy as np

from core.evaluation import Geometry
from core.session import PoseState

from .export import Export


class History(Export):
    def history_controls(self, top):
        from .window import button

        self.history = []
        self.cursor = -1
        self.undo = button("실행 취소", lambda: self.travel(-1))
        self.redo = button("다시 실행", lambda: self.travel(1))
        top.addWidget(self.undo)
        top.addWidget(self.redo)
        self.shortcut("Ctrl+Z", lambda: self.travel(-1))
        self.shortcut("Ctrl+Y", lambda: self.travel(1))
        self.export_controls()

    def initial_state(self) -> PoseState:
        """Loaded positions, marked as GT when both jaws are loaded and GT is on."""
        state = PoseState()
        if all(self.meshes) and self.use_gt.isChecked():
            state = state.with_gt(True)
        return state

    def reset_session(self):
        self.history, self.cursor = [], -1
        self.random_panel.overlay.setChecked(False)
        self.random_panel.summary.hide()
        if all(self.meshes):
            v, _ = self.meshes[0].pair()
            self.geometry = Geometry.from_points(v)
            self.centers = np.array(
                [self.geometry.center, self.meshes[1].pair()[0].mean(0)]
            )
        self.record(self.initial_state())

    def toggle_gt(self, enabled: bool) -> None:
        """Use the loaded positions as GT (or stop). Applies to the next load too."""
        if self.busy or not all(self.meshes):
            return
        if (self.state.reference is not None) != enabled:
            self.record(self.state.with_gt(enabled))
            self.statusBar().showMessage(
                "불러온 위치를 GT로 사용합니다."
                if enabled
                else "GT를 해제했습니다. 오차와 반복 평가는 표시하지 않습니다."
            )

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
        """Both jaws back to the loaded positions. GT stays as it is."""
        self.record(PoseState(reference=self.state.reference), fit=True)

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
        if all(self.meshes):
            # The checkbox follows the shown state, e.g. after undoing a GT change.
            self.use_gt.blockSignals(True)
            self.use_gt.setChecked(self.state.reference is not None)
            self.use_gt.blockSignals(False)
        self.random_panel.sync(self.state)
        self.show_reference()
        self.view.pose(self.pose, self.state.lower)
        self.refresh()
        if n and (previous.trial is not self.state.trial or previous.ai is not self.ai):
            self.view.fit()

    def edit_state(self):
        ready = not self.busy and all(self.meshes)
        self.save.setEnabled(ready)
        self.save_box.setEnabled(not self.busy)
        self.use_gt.setEnabled(not self.busy)
        self.undo.setEnabled(not self.busy and self.cursor > 0)
        self.redo.setEnabled(not self.busy and self.cursor + 1 < len(self.history))
