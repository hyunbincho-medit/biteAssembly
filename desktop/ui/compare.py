"""Side-by-side comparison of the AI input, AI output, refined and GT maxilla poses.

Switching results only moves the maxilla to a stored pose: the model never runs again.
The GT pose is the loaded maxilla carried along with the current mandible.
"""

from __future__ import annotations

from math import isnan

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.session import CHOICES, PoseState

TITLES = {"input": "입력", "ai": "AI", "refined": "보정", "gt": "GT"}
ROWS = (
    ("time", "처리 시간"),
    ("contact", "접촉 비율 ≈"),
    ("pen03", "침투 >0.3 mm ≈"),
    ("p01", "침투 깊이 p01 ≈"),
    ("rmse", "GT RMSE"),
    ("rotation", "GT 회전 오차"),
    ("center", "GT 중심 오차"),
)
GT_ROWS = {"rmse", "rotation", "center"}


def percent(value) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def mm(value, digits: int = 2) -> str:
    return "–" if value is None or isnan(value) else f"{value:.{digits}f} mm"


class ComparePanel(QWidget):
    def __init__(self, choose):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(5)
        head = QHBoxLayout()
        title = QLabel("결과 비교")
        title.setStyleSheet("font-weight:bold")
        head.addWidget(title)
        head.addStretch()
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for key in CHOICES:
            b = QPushButton(TITLES[key])
            b.setCheckable(True)
            b.setMinimumWidth(50)
            b.clicked.connect(lambda _=False, k=key: choose(k))
            self.group.addButton(b)
            self.buttons[key] = b
            head.addWidget(b)
        layout.addLayout(head)
        frame = QFrame()
        frame.setObjectName("compare")
        grid = QGridLayout(frame)
        grid.setContentsMargins(8, 6, 8, 6)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        self.headers = {}
        for c, key in enumerate(CHOICES, 1):
            h = QLabel(TITLES[key])
            h.setObjectName("muted")
            h.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(h, 0, c)
            self.headers[key] = h
        self.cells = {}
        self.row_labels = {}
        for r, (row, label) in enumerate(ROWS, 1):
            name = QLabel(label)
            name.setObjectName("metrics")
            grid.addWidget(name, r, 0)
            self.row_labels[row] = name
            for c, key in enumerate(CHOICES, 1):
                cell = QLabel("–")
                cell.setObjectName("metrics")
                cell.setAlignment(Qt.AlignmentFlag.AlignRight)
                grid.addWidget(cell, r, c)
                self.cells[row, key] = cell
        grid.setColumnStretch(0, 1)
        layout.addWidget(frame)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setObjectName("muted")
        layout.addWidget(self.status)
        note = QLabel(
            "≈ 턱당 8,192점 표본의 접평면 거리 근사이며 실제 침투를 확정하지 않습니다."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)

    def update_state(self, state: PoseState, geometry, enabled: bool) -> None:
        run = state.run
        for key, b in self.buttons.items():
            b.setEnabled(enabled and state.result(key) is not None)
        self.group.setExclusive(False)
        for key, b in self.buttons.items():
            b.setChecked(key == state.choice and state.result(key) is not None)
        self.group.setExclusive(True)
        gt = state.reference is not None
        # The GT column and rows exist only while the loaded positions are GT.
        self.buttons["gt"].setVisible(gt)
        self.headers["gt"].setVisible(gt)
        for (row, key), cell in self.cells.items():
            cell.setVisible(gt or (row not in GT_ROWS and key != "gt"))
        for row in GT_ROWS:
            self.row_labels[row].setVisible(gt)
        for (row, key), cell in self.cells.items():
            cell.setText("–")
        if run is None:
            self.status.setObjectName("muted")
            self.status.setText(
                "AI 자동 정렬 후 입력·AI·보정 결과를 재추론 없이 비교합니다."
                + ("  GT 버튼은 불러온 GT 위치를 보여 줍니다." if gt else "")
            )
            self.restyle()
            return
        t = run.timing
        self.cells["time", "ai"].setText(f"{t['ai_s']:.2f} s")
        if state.refinement is not None and state.refinement.status != "off":
            self.cells["time", "refined"].setText(f"{state.refinement.seconds:.2f} s")
        for key in CHOICES:
            pose = state.result(key)
            if pose is None:
                continue
            m = run.metrics.get(key)
            if m is not None:
                self.cells["contact", key].setText(percent(m["contact_frac"]))
                self.cells["pen03", key].setText(percent(m["pen03_frac"]))
                depth = m["s_p01"]
                self.cells["p01", key].setText(
                    "–"
                    if depth is None or isnan(depth)
                    else ("0.00 mm" if depth >= 0 else mm(-depth))
                )
            if gt and geometry is not None:
                e = geometry.errors(pose, state.target())
                self.cells["rmse", key].setText(mm(e["rmse_mm"]))
                self.cells["rotation", key].setText(f"{e['rotation_deg']:.2f}°")
                self.cells["center", key].setText(mm(e["center_mm"]))
        lines = [
            f"{run.device.upper()} · 전체 {t['total_s']:.2f} s"
            + (
                f" · 모델 로드 {t['model_load_s']:.1f} s 포함"
                if t.get("model_load_s")
                else ""
            )
            + (" · 최초 실행" if run.first_call else "")
        ]
        if run.fallback:
            lines.append("GPU 실행 실패로 CPU에서 계산했습니다.")
        r = state.refinement
        warn = False
        if r is None or r.status == "off":
            lines.append("정밀 보정 OFF · AI 결과를 표시합니다.")
        elif r.status == "ok":
            c = r.info.get("change", {})
            lines.append(
                f"보정 적용 · {r.info.get('iters', 0)}회 반복 · AI 대비 "
                f"{c.get('rotation_deg', 0):.2f}° / {c.get('center_mm', 0):.2f} mm"
            )
        else:
            warn = True
            lines.append(r.reason)
        self.status.setObjectName("status_warn" if warn else "status_ok")
        self.status.setText("\n".join(lines))
        self.restyle()

    def restyle(self) -> None:
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
