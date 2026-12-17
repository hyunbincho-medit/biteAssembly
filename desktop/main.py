import json
import os
import sys
import traceback
from multiprocessing import freeze_support
from pathlib import Path


def main() -> int:
    freeze_support()
    if getattr(sys, "frozen", False):
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    from PySide6.QtWidgets import QApplication

    from ui.window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Bite Alignment")
    w = MainWindow()
    w.resize(
        min(w.width(), int(app.primaryScreen().availableGeometry().width() * 0.93)),
        min(w.height(), int(app.primaryScreen().availableGeometry().height() * 0.90)),
    )
    w.show()
    w.view.Initialize()
    if "--self-test" in sys.argv:
        from selfcheck import verify

        app.processEvents()
        result = verify(w, "--cpu" in sys.argv)
        w.close()
        report().write_text(json.dumps(result, indent=2), encoding="utf8")
        return 0
    return app.exec()


def report() -> Path:
    return Path(os.getenv("TEMP", ".")) / "BiteAlignment-selftest.json"


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        if "--self-test" not in sys.argv:
            raise
        report().write_text(
            json.dumps({"ok": False, "error": traceback.format_exc()}), encoding="utf8"
        )
        sys.exit(1)
