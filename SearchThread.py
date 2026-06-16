from PyQt5.QtCore import Qt, QThread, pyqtSignal
import os

class SearchThread(QThread):
    """搜索后台线程"""
    result = pyqtSignal(str)
    def __init__(self, query, retriever):
        super().__init__()
        self.query = query
        self.retriever = retriever
    def run(self):
        try:
            # 相似度搜索
            #docs = self.db.similarity_search(self.query, k=10)
            docs = self.retriever.invoke(self.query)
            res = ""
            for i, doc in enumerate(docs):
                file_path = doc.metadata['source']
                # 生成超链接
                link = f'<a href="{file_path}">{os.path.basename(file_path)}</a>'
                res += f"===== 结果 {i+1} =====<br>"
                res += f"文件：{link}<br>"
                res += f"内容：{doc.page_content[:500]}...<br><br>"
            self.result.emit(res)
        except Exception as ex:
            self.result.emit(f"搜索失败：{str(ex)}")
