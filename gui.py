from PyQt5.QtWidgets import QMainWindow, QWidget, QApplication, QHBoxLayout, QVBoxLayout,QLabel, QFrame, QFileDialog, QPushButton, QMessageBox,QProgressBar, QScrollArea, QShortcut, QSizePolicy
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap, QImageReader, QKeySequence
from src.captionator.infer import run_inference
from src.captionator.pipeline import Captionator
import sys
import os

os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"
os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"






class imageholder(QLabel):
    imageChanged = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_path = None
        self.original_pixmap = None
        self.initUI()

    def initUI(self):
        self.setObjectName("imageholder")
        self.setProperty("loaded", False)
        self.setText("Click to select an image\nor drop one here")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)

    def repolish(self):
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self.image_path:
            self.select_image()
        super().mousePressEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls:
            return
        file_path = urls[0].toLocalFile()
        if file_path and not self.load_image(file_path):
            QMessageBox.warning(
                self,
                "Unable to load image",
                "The dropped file is not a valid or readable image.",
            )

    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image to Caption",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.gif)",
        )
        if file_path:
            if not self.load_image(file_path):
                QMessageBox.warning(
                    self,
                    "Unable to load image",
                    "The selected file is not a valid or readable image.",
                )

    def load_image(self, file_path):
        reader = QImageReader(file_path)
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            return False

        pixmap = QPixmap.fromImage(image)
        if max(pixmap.width(), pixmap.height()) > 2000:
            pixmap = pixmap.scaled(2000, 2000, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        self.image_path = file_path
        self.original_pixmap = pixmap
        self.setText("")
        self.setProperty("loaded", True)
        self.setCursor(Qt.ArrowCursor)
        self.repolish()
        self.update_image()
        self.imageChanged.emit(True)
        return True

    def clear_image(self):
        self.image_path = None
        self.original_pixmap = None
        self.clear()
        self.setText("Click to select an image\nor drop one here")
        self.setProperty("loaded", False)
        self.setCursor(Qt.PointingHandCursor)
        self.repolish()
        self.imageChanged.emit(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_image()

    def update_image(self):
        if self.original_pixmap is not None:
            scaled_pixmap = self.original_pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.setPixmap(scaled_pixmap)


class Worker(QThread):
    done = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, path, pipeline):
        super().__init__()
        self.path = path
        self.pipeline = pipeline

    def run(self):
        try:
            self.done.emit(run_inference(self.path, self.pipeline))
        except Exception as e:
            self.failed.emit(str(e))


class Button_box(QVBoxLayout):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.title = QLabel("ACTIONS")
        self.title.setObjectName("cardtitle")
        self.generete_btn = QPushButton("Generate Caption")
        self.clear_img_btn = QPushButton("Clear Image")
        self.change_img_btn = QPushButton("Change Image")
        self.generete_btn.setObjectName("primary")
        self.generete_btn.setToolTip("Ctrl+G")
        self.clear_img_btn.setToolTip("Ctrl+L")
        self.change_img_btn.setToolTip("Ctrl+O")
        self.generete_btn.setEnabled(False)
        self.clear_img_btn.setEnabled(False)
        self.setContentsMargins(16, 14, 16, 16)
        self.setSpacing(10)
        self.Add_to_layout()

    def Add_to_layout(self):
        self.addWidget(self.title)
        self.addWidget(self.generete_btn)
        self.addWidget(self.clear_img_btn)
        self.addWidget(self.change_img_btn)


class Prediction_box(QFrame):
    toggled = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.expanded = False
        self.rows = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(8)

        title = QLabel("TOP PREDICTIONS")
        title.setObjectName("cardtitle")

        self.top_label = QLabel("No prediction yet")
        self.top_label.setObjectName("toplabel")
        self.top_label.setWordWrap(True)

        self.top_conf = QLabel("")
        self.top_conf.setObjectName("topconf")

        self.top_bar = QProgressBar()
        self.top_bar.setRange(0, 1000)
        self.top_bar.setTextVisible(False)

        self.toggle_btn = QPushButton("Show top 10  \u25be")
        self.toggle_btn.setObjectName("link")
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.setEnabled(False)
        self.toggle_btn.clicked.connect(self.toggle)

        rows_widget = QWidget()
        rows_widget.setObjectName("rows")
        rows_layout = QVBoxLayout(rows_widget)
        rows_layout.setContentsMargins(0, 0, 6, 0)
        rows_layout.setSpacing(5)

        for _ in range(10):
            name = QLabel("")
            name.setObjectName("rowname")
            name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            percent = QLabel("")
            percent.setObjectName("rowpercent")
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setObjectName("rowbar")
            top_line = QHBoxLayout()
            top_line.setSpacing(6)
            top_line.addWidget(name, 1)
            top_line.addWidget(percent, 0)
            rows_layout.addLayout(top_line)
            rows_layout.addWidget(bar)
            self.rows.append((name, percent, bar))

        rows_layout.addStretch(1)

        self.scroll = QScrollArea()
        self.scroll.setObjectName("plist")
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(rows_widget)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setMinimumHeight(120)
        self.scroll.setMaximumHeight(300)
        self.scroll.setVisible(False)

        layout.addWidget(title)
        layout.addWidget(self.top_label)
        layout.addWidget(self.top_conf)
        layout.addWidget(self.top_bar)
        layout.addWidget(self.toggle_btn)
        layout.addWidget(self.scroll)

    def percent_text(self, percentage):
        if percentage >= 1:
            return f"{percentage:.1f}%"
        return f"{percentage:.2f}%"

    def set_predictions(self, predictions):
        if not predictions:
            return
        top = predictions[0]
        label = top["label"]
        self.top_label.setText(label[:1].upper() + label[1:])
        self.top_conf.setText(f"{self.percent_text(top['percentage'])} confidence")
        self.top_bar.setValue(int(top["score"] * 1000))

        for index, (name, percent, bar) in enumerate(self.rows):
            if index < len(predictions):
                p = predictions[index]
                name.setText(f"{index + 1}.  {p['label']}")
                percent.setText(self.percent_text(p["percentage"]))
                bar.setValue(int(p["score"] * 1000))
            else:
                name.setText("")
                percent.setText("")
                bar.setValue(0)

        self.toggle_btn.setEnabled(True)

    def clear_predictions(self):
        self.top_label.setText("No prediction yet")
        self.top_conf.setText("")
        self.top_bar.setValue(0)
        for name, percent, bar in self.rows:
            name.setText("")
            percent.setText("")
            bar.setValue(0)
        was_expanded = self.expanded
        self.expanded = False
        self.scroll.setVisible(False)
        self.toggle_btn.setText("Show top 10  \u25be")
        self.toggle_btn.setEnabled(False)
        if was_expanded:
            self.toggled.emit(False)

    def toggle(self):
        self.expanded = not self.expanded
        self.scroll.setVisible(self.expanded)
        if self.expanded:
            self.toggle_btn.setText("Hide top 10  \u25b4")
        else:
            self.toggle_btn.setText("Show top 10  \u25be")
        self.toggled.emit(self.expanded)


class Info_box(QFrame):
    def __init__(self, details, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(8)

        title = QLabel("MODEL")
        title.setObjectName("cardtitle")

        rows = "".join(
            f"<tr><td style='color:#8b93a7; padding-right:10px; padding-bottom:5px;' valign='top'>{key}</td>"
            f"<td style='padding-bottom:5px;'>{value}</td></tr>"
            for key, value in details.items()
        )

        body = QLabel(f"<table cellspacing='0' cellpadding='0'>{rows}</table>")
        body.setObjectName("info")
        body.setTextFormat(Qt.RichText)
        body.setWordWrap(True)
        body.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        layout.addWidget(title)
        layout.addWidget(body)
        layout.addStretch(1)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setGeometry(300, 100, 1100, 900)
        self.setMinimumSize(1000, 780)
        self.busy = False
        self.worker = None
        self.job_path = None
        self.image_frame = imageholder()
        self.btn_box = Button_box()
        self.pipeline = Captionator()
        self.pred_box = Prediction_box()
        self.info_box = Info_box(self.pipeline.info())
        self.image_frame.imageChanged.connect(self.update_image_controls)
        self.InitUi()

    def InitUi(self):
        self.Theme()
        self.setWindowTitle("captionator")
        hbox1 = QHBoxLayout()
        vbox1 = QVBoxLayout()
        vbox2 = QVBoxLayout()
        vbox4 = QVBoxLayout()
        vbox5 = QVBoxLayout()
        vbox6 = QVBoxLayout()
        vbox7 = QVBoxLayout()

        hbox1.setContentsMargins(20, 20, 20, 20)
        hbox1.setSpacing(16)
        vbox6.setSpacing(16)
        vbox2.setSpacing(16)
        vbox4.setSpacing(0)
        vbox5.setSpacing(0)
        vbox1.setSpacing(0)
        vbox7.setSpacing(0)
        vbox1.setContentsMargins(0, 0, 0, 0)
        vbox4.setContentsMargins(0, 0, 0, 0)
        vbox5.setContentsMargins(0, 0, 0, 0)
        vbox7.setContentsMargins(0, 0, 0, 0)

        hbox1.addLayout(vbox6, 8)
        vbox6.addLayout(vbox1, 9)
        vbox6.addLayout(vbox7, 1)

        hbox1.addLayout(vbox2, 3)

        self.btn_frame = QFrame()
        self.btn_frame.setObjectName("card")
        self.btn_frame.setLayout(self.btn_box)
        vbox2.addWidget(self.btn_frame)
        vbox2.addLayout(vbox4)
        vbox2.addLayout(vbox5, 1)

        def resize_boxes(expanded):
            vbox2.setStretchFactor(vbox4, 1 if expanded else 0)
            vbox2.setStretchFactor(vbox5, 0 if expanded else 1)

        self.pred_box.toggled.connect(resize_boxes)

        vbox1.addWidget(self.image_frame)

        self.caption_frame = QFrame()
        self.caption_frame.setObjectName("card")
        self.caption_frame.setMinimumHeight(96)
        caption_layout = QVBoxLayout(self.caption_frame)
        caption_layout.setContentsMargins(16, 12, 16, 14)
        caption_layout.setSpacing(6)
        caption_title = QLabel("CAPTION")
        caption_title.setObjectName("cardtitle")
        self.label1 = QLabel("Caption will appear here.")
        self.label1.setObjectName("caption")
        self.label1.setWordWrap(True)
        self.label1.setTextInteractionFlags(Qt.TextSelectableByMouse)
        caption_layout.addWidget(caption_title)
        caption_layout.addWidget(self.label1, 1)

        vbox7.addWidget(self.caption_frame)
        vbox4.addWidget(self.pred_box)
        vbox5.addWidget(self.info_box)

        central_widget = QWidget()
        central_widget.setObjectName("central")
        central_widget.setLayout(hbox1)
        self.setCentralWidget(central_widget)
        self.btn_box.generete_btn.clicked.connect(self.captionate)
        self.btn_box.clear_img_btn.clicked.connect(self.image_frame.clear_image)
        self.btn_box.change_img_btn.clicked.connect(self.change_image)

        QShortcut(QKeySequence("Ctrl+G"), self).activated.connect(self.btn_box.generete_btn.click)
        QShortcut(QKeySequence("Ctrl+L"), self).activated.connect(self.btn_box.clear_img_btn.click)
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self.btn_box.change_img_btn.click)

        self.update_image_controls(self.image_frame.image_path is not None)

    def set_busy(self, busy):
        self.busy = busy
        loaded = self.image_frame.image_path is not None
        self.btn_box.generete_btn.setEnabled(loaded and not busy)
        self.btn_box.clear_img_btn.setEnabled(loaded and not busy)
        self.btn_box.change_img_btn.setEnabled(not busy)
        self.btn_box.generete_btn.setText("Generating..." if busy else "Generate Caption")

    def update_image_controls(self, image_loaded):
        self.set_busy(self.busy)
        self.label1.setText("Caption will appear here.")
        self.pred_box.clear_predictions()

    def captionate(self):
        path = self.image_frame.image_path
        if not path:
            self.label1.setText("Please select an image first.")
            return

        self.job_path = path
        self.set_busy(True)
        self.label1.setText("Generating caption...")
        self.worker = Worker(path, self.pipeline)
        self.worker.done.connect(self.on_result)
        self.worker.failed.connect(self.on_error)
        self.worker.start()

    def on_result(self, result):
        self.set_busy(False)
        if self.image_frame.image_path != self.job_path:
            return
        self.label1.setText(result["caption"])
        self.pred_box.set_predictions(result["predictions"])

    def on_error(self, message):
        self.set_busy(False)
        self.label1.setText("Something went wrong.")
        QMessageBox.warning(self, "Captioning failed", message)

    def change_image(self):
        self.image_frame.select_image()

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait()
        super().closeEvent(event)

    def Theme(self):
        self.setStyleSheet("""
            QWidget#central { background-color: #0f1218; }

            QFrame#card {
                background-color: #171b24;
                border: 1px solid #262c3a;
                border-radius: 12px;
            }

            QFrame#card QLabel {
                background: transparent;
                border: none;
                color: #e6e9f0;
                font-family: "Inter", "Fira Sans", "Segoe UI", "Ubuntu", sans-serif;
                font-size: 11pt;
            }
            QFrame#card QLabel#cardtitle {
                color: #8b93a7;
                font-size: 9pt;
                font-weight: 600;
                letter-spacing: 1px;
            }
            QFrame#card QLabel#caption { font-size: 14pt; color: #f2f4f9; }
            QFrame#card QLabel#toplabel { font-size: 15pt; font-weight: 600; color: #f2f4f9; }
            QFrame#card QLabel#topconf { color: #8b93a7; }
            QFrame#card QLabel#rowname { color: #cfd4e1; }
            QFrame#card QLabel#rowpercent { color: #8b93a7; }
            QFrame#card QLabel#info { color: #e6e9f0; font-size: 10pt; }

            QFrame#card QPushButton {
                background-color: #232a39;
                color: #e6e9f0;
                border: 1px solid #2f384b;
                border-radius: 8px;
                padding: 10px 14px;
                font-size: 10pt;
                font-weight: 600;
            }
            QFrame#card QPushButton:hover { background-color: #2a3346; border-color: #3b4660; }
            QFrame#card QPushButton:pressed { background-color: #1e2433; }
            QFrame#card QPushButton:disabled {
                background-color: #1a1f2b;
                color: #596073;
                border-color: #232a39;
            }

            QFrame#card QPushButton#primary {
                background-color: #5b7cff;
                border: 1px solid #5b7cff;
                color: #ffffff;
            }
            QFrame#card QPushButton#primary:hover { background-color: #6f8dff; border-color: #6f8dff; }
            QFrame#card QPushButton#primary:pressed { background-color: #4a6aed; }
            QFrame#card QPushButton#primary:disabled {
                background-color: #1f2535;
                border-color: #232a39;
                color: #596073;
            }

            QFrame#card QPushButton#link {
                background: transparent;
                border: none;
                color: #8fa5ff;
                text-align: left;
                padding: 4px 0px;
            }
            QFrame#card QPushButton#link:hover { color: #b3c1ff; background: transparent; }
            QFrame#card QPushButton#link:disabled { color: #4a5164; background: transparent; }

            QProgressBar {
                background-color: #232a39;
                border: none;
                border-radius: 3px;
                min-height: 6px;
                max-height: 6px;
            }
            QProgressBar::chunk { background-color: #5b7cff; border-radius: 3px; }
            QProgressBar#rowbar { min-height: 4px; max-height: 4px; border-radius: 2px; }
            QProgressBar#rowbar::chunk { background-color: #4a638f; border-radius: 2px; }

            QScrollArea#plist { background: transparent; border: none; }
            QScrollArea#plist > QWidget > QWidget { background: transparent; }
            QScrollArea#plist QScrollBar:vertical { background: transparent; width: 8px; margin: 0px; }
            QScrollArea#plist QScrollBar::handle:vertical { background: #2f384b; border-radius: 4px; min-height: 20px; }
            QScrollArea#plist QScrollBar::add-line:vertical, QScrollArea#plist QScrollBar::sub-line:vertical { height: 0px; }
            QScrollArea#plist QScrollBar::add-page:vertical, QScrollArea#plist QScrollBar::sub-page:vertical { background: transparent; }

            QLabel#imageholder {
                border: 2px dashed #3a4357;
                border-radius: 14px;
                background-color: #131720;
                font-size: 12pt;
                color: #7d869b;
            }
            QLabel#imageholder:hover { border-color: #5b7cff; background-color: #161b26; }
            QLabel#imageholder[loaded="true"] {
                border: 1px solid #262c3a;
                background-color: #0b0e13;
            }
            QLabel#imageholder[loaded="true"]:hover { border: 1px solid #262c3a; background-color: #0b0e13; }
        """)


if __name__ == "__main__":
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())