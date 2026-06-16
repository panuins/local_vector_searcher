
from QAThread import QAThread
from SearchThread import SearchThread
from VectorizeThread import VectorizeThread
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QTabWidget,
                             QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton,
                             QTextEdit, QFileDialog, QLabel, QMessageBox, QMenu)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QObject, QUrl
from PyQt5.QtGui import QDesktopServices, QClipboard
from PyQt5.QtWidgets import QTextBrowser
import models
import os

dir_path = ""

# ---------------------- 自定义支持右键菜单的 QTextBrowser ----------------------
class LinkTextBrowser(QTextBrowser):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenLinks(False)  # 禁用自动打开，我们自己处理
        self.anchorClicked.connect(self.on_left_click_link)

    def on_left_click_link(self, url):
        """左键点击链接：默认打开文件"""
        file_path = url.toLocalFile()
        if os.path.exists(file_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(file_path))

    def contextMenuEvent(self, event):
        """右键菜单"""
        pos = event.pos()
        anchor = self.anchorAt(pos)
        if not anchor:
            super().contextMenuEvent(event)
            return

        file_path = QUrl(anchor).toLocalFile()
        if not os.path.exists(file_path):
            return

        # 创建右键菜单
        menu = QMenu(self)
        open_file_act = menu.addAction("打开文件")
        open_dir_act = menu.addAction("打开所在目录")
        copy_path_act = menu.addAction("复制文件路径")
        copy_dir_act = menu.addAction("复制目录路径")

        # 执行菜单
        action = menu.exec_(self.mapToGlobal(pos))
        if action == open_file_act:
            QDesktopServices.openUrl(QUrl.fromLocalFile(file_path))
        elif action == open_dir_act:
            dir_path = os.path.dirname(file_path)
            QDesktopServices.openUrl(QUrl.fromLocalFile(dir_path))
        elif action == copy_path_act:
            clipboard = QApplication.clipboard()
            clipboard.setText(file_path)
        elif action == copy_dir_act:
            dir_path = os.path.dirname(file_path)
            clipboard = QApplication.clipboard()
            clipboard.setText(dir_path)

# ---------------------- UI 界面 ----------------------
class FileSearchUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("文件检索与智能问答系统")
        self.setGeometry(100, 100, 900, 700)
        self.retriever = None
        self.init_ui()
        self.data_store = None

    def init_ui(self):
        # 中心部件 + 标签页
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        self.tab_widget = QTabWidget(central_widget)
        self.tab1 = QWidget()  # 页面1：向量搜索
        self.tab2 = QWidget()  # 页面2：智能问答
        self.tab_widget.addTab(self.tab1, "🔍 关键词搜索")
        self.tab_widget.addTab(self.tab2, "💬 智能问答")

        # 初始化两个页面
        self.init_tab1()
        self.init_tab2()
        layout.addWidget(self.tab_widget)

    def init_tab1(self):
        layout = QVBoxLayout()

        # 目录选择
        dir_layout = QHBoxLayout()
        self.dir_input = QLineEdit(self.tab1)
        self.dir_input.setPlaceholderText("选择要检索的文件目录...")
        self.dir_btn = QPushButton("选择目录", self.tab1)
        self.dir_btn.clicked.connect(self.select_dir)
        dir_layout.addWidget(self.dir_input)
        dir_layout.addWidget(self.dir_btn)

        # 向量化按钮
        self.vec_btn = QPushButton("加载目录", self.tab1)
        self.vec_btn.clicked.connect(self.start_vectorize)
        self.vec_btn.setStyleSheet("font-size:14px; padding:6px;")

        # 搜索栏
        search_layout = QHBoxLayout()
        self.search_input = QLineEdit(self.tab1)
        self.search_input.setPlaceholderText("输入关键词/短语搜索...")
        self.search_btn = QPushButton("搜索", self.tab1)
        self.search_btn.clicked.connect(self.start_search)
        search_layout.addWidget(self.search_input)
        search_layout.addWidget(self.search_btn)

        # 日志 & 结果
        self.log_label = QLabel("状态：等待操作...", self.tab1)
        self.result_text = LinkTextBrowser(self.tab1)
        self.result_text.setReadOnly(True)

        # 组装
        layout.addLayout(dir_layout)
        layout.addWidget(self.vec_btn)
        layout.addLayout(search_layout)
        layout.addWidget(self.log_label)
        layout.addWidget(self.result_text)
        self.tab1.setLayout(layout)

    def init_tab2(self):
        layout = QVBoxLayout()
        # 问答输入
        qa_layout = QHBoxLayout()
        self.qa_input = QLineEdit(self.tab2)
        self.qa_input.setPlaceholderText("请提问（基于目录内文件内容）...")
        self.qa_btn = QPushButton("发送问题", self.tab2)
        self.qa_btn.clicked.connect(self.start_qa)
        qa_layout.addWidget(self.qa_input)
        qa_layout.addWidget(self.qa_btn)

        # 对话显示
        self.qa_text = LinkTextBrowser(self.tab2)
        self.qa_text.setReadOnly(True)
        self.qa_text.setStyleSheet("font-size:14px;")

        layout.addLayout(qa_layout)
        layout.addWidget(self.qa_text)
        self.tab2.setLayout(layout)

    # ---------------------- 功能函数 ----------------------
    def select_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "选择目录")
        if dir_path:
            self.dir_input.setText(dir_path)

    def start_vectorize(self):
        dir_path = self.dir_input.text().strip()
        if not dir_path or not os.path.isdir(dir_path):
            QMessageBox.warning(self, "警告", "请选择有效目录！")
            return

        self.vec_btn.setEnabled(False)
        self.log_label.setText("正在处理，请稍候...")
        self.vec_thread = VectorizeThread(dir_path)
        self.vec_thread.progress.connect(self.update_log)
        self.vec_thread.finished.connect(self.vectorize_done)
        self.vec_thread.start()

    def update_log(self, msg):
        print(msg)
        self.log_label.setText(msg)

    def vectorize_done(self, success):
        self.vec_btn.setEnabled(True)
        self.retriever = self.vec_thread.retriever
        self.data_store = self.vec_thread.store
        if success:
            QMessageBox.information(self, "完成", "目录已加载完成，可以开始搜索/问答！")

    def start_search(self):
        if not self.retriever:
            QMessageBox.warning(self, "警告", "请先加载目录！")
            return
        query = self.search_input.text().strip()
        if not query:
            QMessageBox.warning(self, "警告", "请输入搜索内容！")
            return
        self.search_btn.setEnabled(False)
        self.result_text.setHtml("搜索中...")
        self.search_thread = SearchThread(query, self.retriever)
        self.search_thread.result.connect(self.show_search_result)
        self.search_thread.start()

    def show_search_result(self, res):
        self.result_text.setText(res)
        self.search_btn.setEnabled(True)

    def start_qa(self):
        if not self.retriever:
            QMessageBox.warning(self, "警告", "请先加载目录！")
            return
        query = self.qa_input.text().strip()
        if not query:
            QMessageBox.warning(self, "警告", "请输入问题！")
            return
        self.qa_btn.setEnabled(False)
        self.qa_text.append(f"<br>👤 用户：{query}<br>")
        self.qa_text.append("🤖 思考中...")
        dir_path = self.dir_input.text().strip()
        self.qa_thread = QAThread(query, self.retriever, dir_path)
        self.qa_thread.answer.connect(self.show_qa_result)
        self.qa_thread.start()

    def show_qa_result(self, ans):
        self.qa_text.clear()
        self.qa_text.append(ans)
        self.qa_btn.setEnabled(True)
