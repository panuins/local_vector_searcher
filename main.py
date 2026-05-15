import sys
from FileSearchUI import FileSearchUI
from PyQt5.QtWidgets import QApplication

# ---------------------- 启动 ----------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FileSearchUI()
    window.show()
    sys.exit(app.exec_())