STYLE = """
QWidget { color:#e2e9f4; font: 10pt 'Malgun Gothic'; }
QMainWindow, QStatusBar, QScrollArea, #side {background:#111923;}
QScrollArea { border: none; }
#header, QGroupBox { background:#192331; }
QGroupBox {border:1px solid #2c3b4e; border-radius:10px; margin-top:14px; padding:14px 8px 7px; }
QGroupBox::title {subcontrol-origin:margin; left:12px; top:1px; color:#90c5ff; font-weight:bold;}
QPushButton,QComboBox,QSpinBox,QDoubleSpinBox { border:1px solid #35465c; border-radius:5px;
background:#222f40; padding:5px 7px; min-height:20px; }
QSpinBox,QDoubleSpinBox { padding:3px; background:#101a28;}
QPushButton:hover, QPushButton:checked {background:#314c70; border-color:#639fe7;}
QPushButton:disabled,QComboBox:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled {color:#758296;background:#192331;}
QPushButton#primary:enabled {background:#246ce0; border-color:#498fff; font-weight:bold; min-height:29px;}
QPushButton#primary:hover {background:#367df1;}
QLabel#brand {font: bold 15pt 'Segoe UI'; color:#f4f8ff; padding: 4px 12px;}
QLabel#muted {color:#92a6c0; font-size:9pt;}
QProgressBar {background:#0e1621;border:none; border-radius:3px;height:6px;}
QProgressBar::chunk {background:#5dacf9;border-radius:3px;}
QSlider::groove:horizontal {height:4px;background:#40516a;}
QSlider::sub-page:horizontal {background:#66abff;}
QSlider::handle:horizontal {width:12px; margin:-5px 0; background:#c5e0ff; border-radius:6px;}
QToolTip,QMessageBox,QDialog,QComboBox QAbstractItemView {background:#202d3e; color:#f1f5fd;}
QStatusBar::item {border:none;}
QScrollBar:vertical {background:#111923;width:8px;}
QScrollBar::handle:vertical {background:#455a73;min-height:30px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
"""
