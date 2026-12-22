"""MEDIT Blue & White theme for the application chrome.

Colours follow the MEDIT blue background with a white wordmark. The 3D viewer keeps
its dark background and jaw colours.
"""

from pathlib import Path

BLUE = "#004FF0"  # primary: header, primary buttons, selection
BLUE_HOVER = "#1A63FF"
BLUE_PRESSED = "#003CC0"
BLUE_SOFT = "#E8F0FF"  # hover / selected background on white
BACKGROUND = "#F4F7FB"
PANEL = "#FFFFFF"
TEXT = "#17243A"
MUTED = "#5A6A82"
BORDER = "#D6DEEA"
DISABLED_TEXT = "#9AA7BA"
DISABLED_BG = "#EEF1F6"
SUCCESS = "#0B7A53"
WARNING = "#B54708"
# Legend swatches = viewer jaw colours (visualization.viewer.COLORS).
JAW_SWATCH = ("#F2D9B0", "#66B5FC")
# Spin/combo arrows (MUTED, DISABLED_TEXT fills). Qt draws no arrow once the frame is styled.
ICONS = (Path(__file__).resolve().parent / "icons").as_posix()

STYLE = f"""
QWidget {{ color:{TEXT}; font: 10pt 'Malgun Gothic'; }}
QMainWindow, #side, QScrollArea, QScrollArea > QWidget > QWidget#side {{ background:{BACKGROUND}; }}
QScrollArea {{ border:none; }}
#header {{ background:{BLUE}; }}
QLabel#brand {{ font: bold 15pt 'Segoe UI'; color:#FFFFFF; padding:4px 10px; }}
QLabel#badge {{ color:#FFFFFF; background:rgba(255,255,255,0.18); border-radius:9px;
    padding:2px 9px; font-size:8.5pt; }}
#header QPushButton {{ color:#FFFFFF; background:transparent; border:1px solid rgba(255,255,255,0.35);
    border-radius:5px; padding:4px 9px; min-height:20px; }}
#header QPushButton:hover {{ background:rgba(255,255,255,0.16); border-color:#FFFFFF; }}
#header QPushButton:pressed {{ background:rgba(0,0,0,0.18); }}
#header QPushButton:focus {{ border:1px solid #FFFFFF; }}
#header QPushButton:disabled {{ color:rgba(255,255,255,0.45); border-color:rgba(255,255,255,0.18); }}
QGroupBox {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px;
    margin-top:14px; padding:14px 8px 7px; }}
QGroupBox::title {{ subcontrol-origin:margin; left:12px; top:1px; color:{BLUE}; font-weight:bold; }}
QGroupBox:disabled {{ background:#FAFBFD; }}
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {{ border:1px solid #C5D0DF; border-radius:5px;
    background:{PANEL}; padding:5px 7px; min-height:20px; }}
QSpinBox, QDoubleSpinBox {{ padding:3px; padding-right:20px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin:border; width:18px;
    border:none; border-left:1px solid {BORDER}; background:transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position:top right; border-top-right-radius:5px; }}
QAbstractSpinBox::down-button {{ subcontrol-position:bottom right; border-bottom-right-radius:5px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background:{BLUE_SOFT}; }}
QAbstractSpinBox::up-arrow {{ image:url("{ICONS}/up.svg"); width:10px; height:7px; }}
QAbstractSpinBox::down-arrow {{ image:url("{ICONS}/down.svg"); width:10px; height:7px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{ image:url("{ICONS}/up_disabled.svg"); }}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{
    image:url("{ICONS}/down_disabled.svg"); }}
QComboBox {{ padding-right:22px; }}
QComboBox::drop-down {{ subcontrol-origin:padding; subcontrol-position:center right; width:22px; border:none; }}
QComboBox::down-arrow {{ image:url("{ICONS}/down.svg"); width:10px; height:7px; }}
QComboBox::down-arrow:disabled {{ image:url("{ICONS}/down_disabled.svg"); }}
QPushButton:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color:{BLUE}; }}
QPushButton:hover {{ background:{BLUE_SOFT}; }}
QPushButton:pressed {{ background:#D6E4FF; }}
QPushButton:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border:1px solid {BLUE}; }}
QPushButton:checked {{ background:{BLUE}; border-color:{BLUE}; color:#FFFFFF; font-weight:bold; }}
QPushButton:checked:hover {{ background:{BLUE_HOVER}; }}
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color:{DISABLED_TEXT}; background:{DISABLED_BG}; border-color:{BORDER}; }}
QPushButton#primary {{ min-height:29px; font-weight:bold; }}
QPushButton#primary:enabled {{ background:{BLUE}; border-color:{BLUE}; color:#FFFFFF; }}
QPushButton#primary:hover {{ background:{BLUE_HOVER}; }}
QPushButton#primary:pressed {{ background:{BLUE_PRESSED}; }}
QPushButton#primary:focus {{ border:2px solid {BLUE_PRESSED}; }}
QPushButton#toggle {{ text-align:left; padding-left:10px; font-weight:bold; color:{BLUE}; }}
QPushButton#toggle:checked {{ color:#FFFFFF; }}
QComboBox QAbstractItemView {{ background:{PANEL}; color:{TEXT}; selection-background-color:{BLUE};
    selection-color:#FFFFFF; border:1px solid {BORDER}; }}
QCheckBox:disabled, QLabel:disabled {{ color:{DISABLED_TEXT}; }}
QLabel#muted {{ color:{MUTED}; font-size:9pt; }}
QLabel#status_ok {{ color:{SUCCESS}; font-size:9pt; }}
QLabel#status_warn {{ color:{WARNING}; font-size:9pt; }}
QLabel#reference {{ color:{SUCCESS}; font-weight:bold; }}
QLabel#metrics {{ font: 9pt 'Malgun Gothic'; }}
QFrame#compare {{ background:{BACKGROUND}; border:1px solid {BORDER}; border-radius:6px; }}
QStatusBar {{ background:{PANEL}; border-top:1px solid {BORDER}; color:{TEXT}; }}
QStatusBar::item {{ border:none; }}
QStatusBar QLabel {{ color:{MUTED}; }}
QProgressBar {{ background:#E3E9F2; border:none; border-radius:3px; height:6px; }}
QProgressBar::chunk {{ background:{BLUE}; border-radius:3px; }}
QSlider::groove:horizontal {{ height:4px; background:#D5DDEA; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:{BLUE}; border-radius:2px; }}
QSlider::handle:horizontal {{ width:14px; margin:-6px 0; background:{PANEL}; border:2px solid {BLUE};
    border-radius:8px; }}
QSlider::handle:horizontal:disabled {{ border-color:{DISABLED_TEXT}; }}
QToolTip {{ background:{TEXT}; color:#FFFFFF; border:none; padding:4px; }}
QMessageBox, QDialog, QInputDialog {{ background:{PANEL}; }}
QScrollBar:vertical {{ background:{BACKGROUND}; width:9px; }}
QScrollBar::handle:vertical {{ background:#C3CDDC; min-height:30px; border-radius:4px; }}
QScrollBar::handle:vertical:hover {{ background:#9FB0C8; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
"""


def apply_theme(app) -> None:
    """Fusion style with a matching palette so native indicators use MEDIT blue."""
    from PySide6.QtGui import QColor, QPalette

    app.setStyle("Fusion")
    p = QPalette()
    for role, colour in (
        (QPalette.ColorRole.Window, BACKGROUND),
        (QPalette.ColorRole.WindowText, TEXT),
        (QPalette.ColorRole.Base, PANEL),
        (QPalette.ColorRole.AlternateBase, BACKGROUND),
        (QPalette.ColorRole.Text, TEXT),
        (QPalette.ColorRole.Button, PANEL),
        (QPalette.ColorRole.ButtonText, TEXT),
        (QPalette.ColorRole.Highlight, BLUE),
        (QPalette.ColorRole.HighlightedText, "#FFFFFF"),
        (QPalette.ColorRole.ToolTipBase, TEXT),
        (QPalette.ColorRole.ToolTipText, "#FFFFFF"),
        (QPalette.ColorRole.PlaceholderText, MUTED),
    ):
        p.setColor(role, QColor(colour))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(DISABLED_TEXT))
    app.setPalette(p)
