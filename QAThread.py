# LangChain 核心模块
from langchain_community.document_loaders import TextLoader, UnstructuredMarkdownLoader
from langchain_core.output_parsers import StrOutputParser   # 字符串输出解析器
from langchain_core.runnables import RunnableParallel  # 可运行的映射
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

from PyQt5.QtCore import Qt, QThread, pyqtSignal
import os
import models

class QAThread(QThread):
    """问答后台线程"""
    answer = pyqtSignal(str)
    def __init__(self, query, db):
        super().__init__()
        self.query = query
        self.db = db
    def run(self):
        try:
            # 构建检索问答链
            client = models.get_chat_model()
            prompt =  ChatPromptTemplate.from_template("根据下面的文档回答问题，不要编造，如果无法回答，请回复“未找到合适的文档”:\n\n{doc}\n\n问题: {question}") 
            # 生成问题回答链
            # retriever.invoke将上面对摘要进行检索，但是通过关联ID获得原始文档，最终返回原始文档的过程全部都包含完成了
            chain = RunnableParallel({
                "doc": lambda x: retriever.invoke(x["question"]),
                "question": lambda x: x["question"]
            }) | prompt | client

            # 生成问题回答
            retrieved_docs = retriever.invoke(self.query) 
            print("/n-------------检索到的文档--------------")
            print(retrieved_docs)
            if len(retrieved_docs) == 0:
                self.answer.emit("未找到合适的文档")
                return
            llm_answer = chain.invoke({"question": self.query})
            print("-------------回答--------------")
            print(llm_answer)
            # retriever.invoke(query)  1.向量数据库中检索摘要向量   2.匹配对应的原始文档并返回
            sources = []
            source_links = []
            for doc in llm_answer["source_documents"]:
                fp = doc.metadata['source']
                if fp not in sources:
                    sources.append(fp)
                    source_links.append(f'<a href="{fp}">{os.path.basename(fp)}</a>')
            final = f"🤖 回答：<br>{llm_answer}<br><br>📄 参考文件：{', '.join(set(source_links))}"
            self.answer.emit(final)
        except Exception as e:
            self.answer.emit(f"问答失败：{str(e)}")
