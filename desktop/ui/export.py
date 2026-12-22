"""03 결과 저장: aligned meshes, transform.json and, optionally, the random input pose."""

from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QMessageBox

from mesh_io.exporter import export_files


class Export:
    def export_controls(self):
        from .window import button, row

        group = self.group("03    결과 저장")
        self.save_box = group.parentWidget()
        self.save_inputs = QCheckBox("무작위 변환 입력도 저장")
        self.save_inputs.setChecked(True)
        self.save_inputs.setToolTip(
            "무작위 변환을 적용한 상·하악을 maxilla_input, mandible_input으로 함께 "
            "저장합니다. 무작위 변환을 적용하지 않았으면 만들지 않습니다."
        )
        group.addWidget(self.save_inputs)
        self.format = QComboBox()
        self.format.addItems(["STL", "PLY"])
        self.save = button("결과 저장   Ctrl+S", self.export)
        self.shortcut("Ctrl+S", self.export)
        row(group, self.format, self.save)

    def export(self):
        if not self.save.isEnabled():
            return
        folder = QFileDialog.getExistingDirectory(self, "결과 폴더를 만들 위치 선택")
        if folder:
            self.save_to(Path(folder))

    def save_to(self, directory: Path):
        upper, lower = self.meshes
        args = (directory, self.format.currentText().lower(), lower, upper, self.state)
        inputs = self.save_inputs.isChecked()
        self.start(
            "정렬 결과 저장 중",
            lambda job: export_files(*args, inputs=inputs),
            self.saved,
        )

    def saved(self, path):
        note = ""
        if self.save_inputs.isChecked():
            note = (
                "\n무작위 변환 입력: maxilla_input, mandible_input"
                if self.state.trial is not None
                else "\n무작위 변환을 적용하지 않아 입력 파일은 만들지 않았습니다."
            )
        self.statusBar().showMessage("결과 저장 완료" + note.replace("\n", "  ·  "))
        QMessageBox.information(self, "저장 완료", str(path) + note)
