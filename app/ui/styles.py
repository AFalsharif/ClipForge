"""Dark theme colors, Qt stylesheet, and application theme setup for ClipForge."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory

BG = "#12151C"
CARD = "#1B202C"
CARD_HOVER = "#242A38"
BORDER = "#2A3142"
ACCENT = "#6C5CE7"
ACCENT_HOVER = "#7D6FF0"
ACCENT_2 = "#00D2D3"
SPIKE = "#FFA62B"
TEXT = "#E6E9EF"
MUTED = "#8A93A6"
DANGER = "#FF6B6B"
SUCCESS = "#2ED573"

STATUS_COLORS: dict[str, str] = {
    "pending": MUTED,
    "analyzing": ACCENT_2,
    "ready": SUCCESS,
    "error": DANGER,
}

DARK_QSS: str = f"""
QMainWindow, QDialog {{
    background-color: {BG};
}}
QWidget {{
    background-color: {BG};
    color: {TEXT};
    selection-background-color: {ACCENT};
    selection-color: {TEXT};
}}
QLabel {{
    background: transparent;
}}
QLabel[muted="true"] {{
    color: {MUTED};
}}
QPushButton {{
    background-color: {CARD};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 14px;
}}
QPushButton:hover {{
    background-color: {CARD_HOVER};
    border-color: {ACCENT};
}}
QPushButton:pressed {{
    background-color: {BORDER};
}}
QPushButton:disabled {{
    color: {MUTED};
    background-color: {BG};
    border-color: {BORDER};
}}
QPushButton#primary, QPushButton[primary="true"] {{
    background-color: {ACCENT};
    border: 1px solid {ACCENT};
    color: #FFFFFF;
    font-weight: 600;
}}
QPushButton#primary:hover, QPushButton[primary="true"]:hover {{
    background-color: {ACCENT_HOVER};
}}
QPushButton#primary:disabled, QPushButton[primary="true"]:disabled {{
    background-color: {BORDER};
    border-color: {BORDER};
    color: {MUTED};
}}
QListWidget {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 4px;
    outline: none;
}}
QListWidget::item {{
    border-radius: 6px;
    margin: 2px;
}}
QListWidget::item:hover {{
    background-color: {CARD_HOVER};
}}
QListWidget::item:selected {{
    background-color: rgba(108, 92, 231, 0.35);
    border: 1px solid {ACCENT};
}}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background-color: {CARD};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 4px 8px;
    min-height: 20px;
}}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background-color: {CARD};
    color: {TEXT};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT};
}}
QCheckBox, QRadioButton {{
    background: transparent;
    spacing: 6px;
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 16px;
    height: 16px;
}}
QCheckBox::indicator {{
    border: 1px solid {MUTED};
    border-radius: 3px;
    background-color: {CARD};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}
QProgressBar {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    border-radius: 5px;
    text-align: center;
    color: {TEXT};
    min-height: 16px;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 4px;
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    top: -1px;
}}
QTabBar::tab {{
    background-color: {CARD};
    color: {MUTED};
    padding: 7px 16px;
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background-color: {BG};
    color: {TEXT};
    border-color: {ACCENT};
}}
QPlainTextEdit, QTextEdit {{
    background-color: {CARD};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 4px;
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: {BORDER};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {TEXT};
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSplitter::handle {{
    background-color: {BORDER};
}}
QSplitter::handle:horizontal {{
    width: 3px;
}}
QSplitter::handle:vertical {{
    height: 3px;
}}
QSplitter::handle:hover {{
    background-color: {ACCENT};
}}
QToolTip {{
    background-color: {CARD};
    color: {TEXT};
    border: 1px solid {ACCENT};
    padding: 4px;
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 8px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: {ACCENT_2};
}}
QScrollBar:vertical {{
    background: {BG};
    width: 10px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0px;
    width: 0px;
}}
"""


def build_dark_palette() -> QPalette:
    """Return a dark QPalette matching the ClipForge color constants."""
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor(CARD))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(CARD_HOVER))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(CARD))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor(CARD))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(DANGER))
    palette.setColor(QPalette.ColorRole.Link, QColor(ACCENT_2))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(MUTED))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(MUTED))
    return palette


def apply_theme(app: QApplication) -> None:
    """Apply Fusion style, dark palette, stylesheet, and Segoe UI font to the app."""
    fusion = QStyleFactory.create("Fusion")
    if fusion is not None:
        app.setStyle(fusion)
    app.setPalette(build_dark_palette())
    # Arabic glyphs fall back to Windows' Arabic-capable fonts automatically.
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(DARK_QSS)


__all__ = [
    "BG",
    "CARD",
    "CARD_HOVER",
    "BORDER",
    "ACCENT",
    "ACCENT_HOVER",
    "ACCENT_2",
    "SPIKE",
    "TEXT",
    "MUTED",
    "DANGER",
    "SUCCESS",
    "STATUS_COLORS",
    "DARK_QSS",
    "build_dark_palette",
    "apply_theme",
]
