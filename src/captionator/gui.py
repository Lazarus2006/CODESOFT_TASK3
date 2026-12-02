from PyQt5.QtWidgets import QMainWindow , QWidget , QApplication , QHBoxLayout , QVBoxLayout , QLabel , QFrame , QFileDialog
from PyQt5.QtCore import Qt 
from PyQt5.QtGui import QPixmap
import sys


class imageholder(QLabel):
    def __init__(self , parent= None):
        super().__init__(parent)
        self.image_path = None
        self.original_pixmap = None
        self.initUI()

    def initUI(self):
        self.setText("Click to select an image")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 320)
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #aaa;
                border-radius: 8px;
                background-color: #f9f9f9;
                font-size: 14px;
                color: #666;
            }
            QLabel:hover {
                background-color: #f0f0f0;
                border-color: #888;
            }
        """)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and not self.image_path:
            self.select_image()
        super().mousePressEvent(event)

    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image to Caption",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.gif)",
        )
        if file_path:
            self.load_image(file_path)

    def load_image(self , file_path):
        pixmap = QPixmap(file_path)
        if pixmap.isNull():
            self.setText("Unable to load image. Please select a valid image.")
            return

        self.image_path = file_path
        self.original_pixmap = pixmap
        self.update_image()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_image()

    def update_image(self):
        if self.original_pixmap is not None:
            scaled_pixmap = self.original_pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.setPixmap(scaled_pixmap)



class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setGeometry(300 , 300, 1000 , 1000)
        self.image_frame = imageholder()
        self.InitUi()



    def InitUi(self):
        self.Theme()
        self.setWindowTitle("captionator")
        hbox1 = QHBoxLayout()
        vbox1 = QVBoxLayout()
        vbox2 = QVBoxLayout()
        vbox3 = QVBoxLayout()
        vbox4 = QVBoxLayout()

        hbox1.addLayout(vbox1)
        hbox1.addLayout(vbox2)
        vbox2.addLayout(vbox3)
        vbox2.addLayout(vbox4)

        
        

        
        
        vbox1.addWidget(self.image_frame)


        


        central_widget = QWidget()
        central_widget.setLayout(hbox1)
        self.setCentralWidget(central_widget)
        


    def Theme(self):
        self.setStyleSheet("background-color: grey;")
        


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())



