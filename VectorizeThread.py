
# LangChain 核心模块
#from langchain_classic.retrievers import ParentDocumentRetriever

from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_community.vectorstores import FAISS
#from langchain_community.docstore.in_memory import InMemoryDocstore
#from langchain_core.stores import InMemoryStore
#from langchain.storage import InMemoryStore
from langchain_core.documents import Document
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from LocalTextRetriever import LocalTextRetriever
import FileLoader
import chardet
import StoreManager
import os
import models
import binascii
import faiss
import uuid

def generate_uuid() -> str:
    """
    生成一个标准的 UUID 字符串 (UUID4 版本，随机生成，最常用)
    :return: 不带花括号的纯 UUID 字符串
    """
    # 生成 UUID4 对象并转为字符串
    return str(uuid.uuid4())

def string_to_hex(s):
    hex_str = binascii.hexlify(s.encode()).decode()
    return hex_str

# ---------------------- 后台工作线程（防止UI卡死） ----------------------
class VectorizeThread(QThread):
    """文件向量化后台线程"""
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool)
    store = None
    retriever = None
    dir_path = ""

    def __init__(self, dir_path):
        super().__init__()
        self.dir_path = dir_path
        self.retriever = None

    # ====================== 核心功能：添加文件（自动记录SQLite） ======================
    def add_file(self, file_path: str):
        if not os.path.exists(file_path):
            print(f"❌ File not exist: {file_path}")
            return None

        id = self.store.get_ids_by_path(file_path)

        if id is None:
            docs = FileLoader.load_file(file_path)
            add_docs = []
            if len(docs) == 0:
                return None

            #print("before add document")
            # 添加到检索器，获得 doc_id
            for doc in docs:
                add_docs.append(doc)
            #print("add_file: length:", len(docs),len(add_docs))
            doc_idlist = self.retriever.add_documents(add_docs)
            print(doc_idlist)
            #print("document added")

            # 记录到 SQLite
            self.store.add_doc_map(doc_idlist, file_path)
            print(f"✅ File {file_path} loaded. IDs = {doc_idlist}")
            return doc_idlist
        # except Exception as ex:
            # print(f"❌ Load {file_path} failed. Exception: {str(ex)}")
            # return None
        else:
            mtime = self.store.get_doc_mtime_by_path(file_path)
            now_mtime = int(os.path.getmtime(file_path))
            # 如果文件修改时间变化，则重新向量化
            if int(mtime) != now_mtime:
                self.delete_file(file_path)
                docs = FileLoader.load_file(file_path)
                add_docs = []

                #print("before update document")
                # 添加到检索器，获得 doc_id
                for doc in docs:
                    add_docs.append(doc)
                #print("add_file: length:", len(docs),len(add_docs))
                doc_idlist = self.retriever.add_documents(add_docs)
                print(doc_idlist)
                #print("document updated")

                # 记录到 SQLite
                self.store.add_doc_map(doc_idlist, file_path)
                print(f"✅ File {file_path} loaded. IDs = {doc_idlist}")
                return doc_idlist

            return id

    # ====================== 核心功能：按路径删除（自动删SQLite+向量库+docstore） ======================
    def delete_file(self, file_path: str):
        doc_id = self.store.delete_doc_by_path(file_path)
        if not doc_id:
            print(f"Remove record of file {file_path} failed.")

    # ====================== 清空全部 ======================
    def clear_all(self):
        # 清空 SQLite
        self.store.clear_all_doc_map()

    def run(self):
        try:
            self.progress.emit("开始加载文件...")
            # 1. 加载支持的文件：md/txt/html
            docs = []
            split_docs = []
            supported_ext = [".txt", ".md", ".html", ".pdf"]
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1024,
                chunk_overlap=100
            )
            child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=256,
                chunk_overlap=30
            )

            #print("create stores")
            embeddings = models.get_vector_model()
            self.store = StoreManager.StoreDB(self.dir_path, embeddings)
            #print("record:",self.store.list_all_documents())

            self.retriever = LocalTextRetriever(
                vectorstore=self.store.vector_store,
                byte_store=self.store.doc_store, # 文档存储对象
                child_splitter=child_splitter, # 子文档分割器，子文档存储到向量数据库
                parent_splitter=text_splitter,# 主文档分割器，主文档存储到内存中
                search_kwargs={"k": 10},  # topK = 5,相似度最高的子文档块
            )

            success = 0
            count = 0
            failed = 0
            file_list = []
            for root, dirs, files in os.walk(self.dir_path):
                for file in files:
                    ext = os.path.splitext(file)[1].lower()
                    if ext in supported_ext:
                        file_path = os.path.join(root, file)
                        file_list.append(file_path)
            for file_path in file_list:
                id = self.add_file(file_path)
                if id is None:
                    failed = failed+1
                    print(f"Load {file} failed.")
                    self.progress.emit(f"加载失败：{file}")
                    continue
                success = success+1
                self.progress.emit(f"已加载{success}/{len(file_list)}个文档")

            print("loading complete....")
            self.progress.emit("✅ 加载完成！")
            self.finished.emit(True)
        except Exception as ex:
            self.progress.emit(f"❌ 错误：{str(ex)}")
            self.finished.emit(False)
