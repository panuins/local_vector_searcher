import sys
from FileSearchUI import FileSearchUI
from PyQt5.QtWidgets import QApplication

from langchain_core.globals import set_debug

# ---------------------- 启动 ----------------------
if __name__ == "__main__":
    set_debug(True)
    app = QApplication(sys.argv)
    window = FileSearchUI()
    window.show()
    sys.exit(app.exec_())