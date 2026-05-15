
# LangChain 核心模块
from langchain_community.document_loaders import TextLoader, UnstructuredMarkdownLoader
#from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_core.stores import InMemoryStore
#from langchain.storage import InMemoryStore
from langchain_core.documents import Document
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from FileCleaner import FileCleaner
import os
import models
import binascii
import faiss

def string_to_hex(s):
    hex_str = binascii.hexlify(s.encode()).decode()
    return hex_str

# ---------------------- 后台工作线程（防止UI卡死） ----------------------
class VectorizeThread(QThread):
    """文件向量化后台线程"""
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool)
    vector_store = None
    retriever = None
    cleaner = FileCleaner()

    def __init__(self, dir_path, vector_store_path="./vector_store"):
        super().__init__()
        self.dir_path = dir_path
        self.vector_store_path = vector_store_path
        self.retriever = None

    def load_file(self, file_path):
        loaded_docs = None
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            #loader = UnstructuredMarkdownLoader(file_path)
            loader = OpenDataLoaderPDFLoader(
                file_path=[file_path],  # pdf文件路径format="markdown",  # 格式
                quiet=True,  # 是否静默
                use_struct_tree=True,  # 是否使用结构树
                split_pages=False,  # 是否分页
                sanitize=True,  # 是否清洗数据
            )
            return loader.load()
        elif ext == ".md":
            #with open(file_path, 'r', encoding='utf-8') as f:
            #    loaded_docs = f.read()
            #loader = UnstructuredMarkdownLoader(file_path)
            loader = TextLoader(file_path, encoding="utf-8")
            loaded_docs = loader.load()
            self.cleaner.clean_markdown_docs(loaded_docs)
        elif ext == ".html" or ext == ".htm":
            #with open(file_path, 'r', encoding='utf-8') as f:
            #    loaded_docs = f.read()
            loader = TextLoader(file_path, encoding="utf-8")
            loaded_docs = loader.load()
            self.cleaner.clean_html_docs(loaded_docs)
        else:
            #with open(file_path, 'r', encoding='utf-8') as f:
            #    loaded_docs = f.read()
            loader = TextLoader(file_path, encoding="utf-8")
            loaded_docs = loader.load()
        #doc = Document(
        #    page_content=loaded_docs,
        #    metadata={"source": file_path})
        return loaded_docs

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

            embeddings = models.get_vector_model()
            index_name = "store_"+string_to_hex(self.dir_path)
            index_file_path = os.path.join(self.vector_store_path, f"{index_name}.faiss")
            self.store = InMemoryStore()
            if os.path.exists(index_file_path):
                print("索引文件已存在，直接加载...")
                self.vector_store = FAISS.load_local(index_folder_path, embeddings, index_name, allow_dangerous_deserialization=True)
                self.retriever = ParentDocumentRetriever(
                    vectorstore=self.vector_store,
                    docstore=self.store, # 文档存储对象
                    child_splitter=child_splitter, # 子文档分割器，子文档存储到向量数据库
                    parent_splitter=text_splitter,# 主文档分割器，主文档存储到内存中
                    search_kwargs={"k": 10},  # topK = 5,相似度最高的子文档块
                )
            else:
                print("索引文件不存在，创建并保存索引...")
                # 创建向量存储
                index = faiss.IndexFlatL2(len(embeddings.embed_query("faiss_index")))
                self.vector_store = FAISS(
                    embedding_function=embeddings,
                    index=index,
                    docstore=InMemoryDocstore(),
                    index_to_docstore_id={},
                )
                self.retriever = ParentDocumentRetriever(
                    vectorstore=self.vector_store,
                    docstore=self.store, # 文档存储对象
                    child_splitter=child_splitter, # 子文档分割器，子文档存储到向量数据库
                    parent_splitter=text_splitter,# 主文档分割器，主文档存储到内存中
                    search_kwargs={"k": 10},  # topK = 5,相似度最高的子文档块
                )

            i = 0
            count = 0
            for root, dirs, files in os.walk(self.dir_path):
                count = count + len(files)
            for root, dirs, files in os.walk(self.dir_path):
                for file in files:
                    ext = os.path.splitext(file)[1].lower()
                    if ext in supported_ext:
                        file_path = os.path.join(root, file)
                        try:
                            loaded_docs = self.load_file(file_path)
                            
                            #print(loaded_docs)
                            #docs.extend(loaded_docs)
                            #docs = loaded_docs
                            print(f"{file} loaded")
                            #self.progress.emit(f"已加载：{file}")
                            print("vectorizing")
                            i=i+1
                            self.progress.emit(f"加载({i}/{count})：{file}")
                            self.retriever.add_documents(loaded_docs)
                        except Exception as e:
                            print(f"Load {file} failed. {str(e)}")
                            self.progress.emit(f"加载失败：{file}，错误：{str(e)}")

            # self.db = FAISS.from_documents(valid_docs, embeddings)
            # 保存索引
            # self.db.save_local(self.vector_store_path)
            print("loading complete....")
            self.progress.emit("✅ 加载完成！")
            self.finished.emit(True)

        except Exception as e:
            self.progress.emit(f"❌ 错误：{str(e)}")
            self.finished.emit(False)
