import os
import sqlite3
import uuid
from pathlib import Path
from langchain_classic.storage import LocalFileStore
#from langchain_community.storage.file_system import LocalFileStore
from langchain_classic.storage import create_kv_docstore
#from langchain_community.storage import SQLAlchemyStore
import sqlalchemy
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
#from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from chromadb.api.types import Where
import faiss
import hashlib

# ====================== 配置 ======================
STORE_DIR = "store"
VECTOR_DIR = os.path.join(STORE_DIR,"chroma_vector_db")
DOCSTORE_DIR = os.path.join(STORE_DIR,"local_docstore")
DB_PATH_PREFIX = os.path.join(STORE_DIR,"docdb_")  # SQLite 数据库文件
COLLECTION_NAME = "parent_child_docs"

os.makedirs(STORE_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)
os.makedirs(DOCSTORE_DIR, exist_ok=True)

def get_sha256_hex(input_str: str) -> str:
    """
    计算字符串的 SHA256 哈希值，返回十六进制(hex)字符串
    
    参数:
        input_str: 任意输入字符串
    返回:
        64位长度的 SHA256 hex 字符串
    """
    # 1. 字符串必须编码为字节串 (推荐 utf-8)
    encoded_bytes = input_str.encode('utf-8')
    
    # 2. 创建 sha256 对象并更新数据
    sha256_hash = hashlib.sha256(encoded_bytes)
    
    # 3. 获取十六进制格式的哈希结果
    hex_result = sha256_hash.hexdigest()
    
    return hex_result

def string_to_hex(s):
    hex_str = binascii.hexlify(s.encode()).decode()
    return hex_str

def normalize_path(path: str) -> str:
    """
    标准化文件路径，无视符号链接/软链接，返回规范的绝对路径
    
    参数:
        path: 输入的原始路径（相对/绝对均可）
    
    返回:
        标准化后的绝对路径
    """
    # 第一步：获取绝对路径（不解析软链接）
    abs_path = os.path.abspath(path)
    
    # 第二步：标准化路径（处理../ ./ 多余斜杠，核心函数）
    # normpath 不会跟随符号链接，完全满足需求
    normalized_path = os.path.normpath(abs_path)
    
    return normalized_path

class StoreDB:
    def __init__(self, dest_root_path, embedding_model):
        #print("init storedb")
        self.id = get_sha256_hex(normalize_path(dest_root_path))
        #print("init storedb0")
        self.db_path = DB_PATH_PREFIX+self.id+".sqlite"
        #print("sqlite db path=",db_path)
        self.doc_index_db=None
        self.openDb()
        #print("init storedb1")
        c = self.doc_index_db.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS document_map (
                id TEXT PRIMARY KEY,
                path TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                lastModified TIMESTAMP NOT NULL
            )
        ''')
        self.doc_index_db.commit()
        self.closeDb()
        #print("init storedb2")

        self.doc_store = LocalFileStore(os.path.join(DOCSTORE_DIR, "doc_" + self.id))
        #self.chunk_store = create_kv_docstore(self.doc_store)
        #self.vector_file_path = os.path.join(VECTOR_DIR, f"{self.id}.faiss")
        #index = faiss.IndexFlatL2(len(embedding_model.embed_query("index")))
        #print("init storedb3")
        #if os.path.exists(self.vector_file_path):
        #    print("Faiss db file exist, loading...")
        #    self.vector_store = FAISS.load_local(VECTOR_DIR, embedding_model, self.id, allow_dangerous_deserialization=True)
        #else:
        #    print("Faiss db file not exist, create a new db.")
        #    self.vector_store = FAISS(
        #        embedding_function=embedding_model,
        #        index=index,
        #        docstore=self.chunk_store,
        #        index_to_docstore_id={},
        #    )
        self.vector_store = Chroma(
            embedding_function=embedding_model,
            persist_directory=VECTOR_DIR,
            collection_name=self.id)
        self.embedding_model = embedding_model
        #print("store db inited")

    # def __del__(self):
    #     if Not self.doc_index_db is None:
    #         print("delete store db")
    #         self.doc_index_db.close()

    def openDb(self):
        if self.doc_index_db is None:
            self.doc_index_db = sqlite3.connect(self.db_path)

    def closeDb(self):
        self.doc_index_db.close()
        self.doc_index_db = None

    # ====================== SQLite 工具函数 ======================
    def add_doc_map(self, doc_id: str, path: str):
        filename = os.path.basename(path)
        self.openDb()
        c = self.doc_index_db.cursor()
        try:
            mtime_timestamp = int(os.path.getmtime(path))
            c.execute(
                "INSERT OR REPLACE INTO document_map (id, path, filename, lastModified) VALUES (?, ?, ?, ?)",
                (doc_id, path, filename, mtime_timestamp)
            )
            self.doc_index_db.commit()
        except Exception as ex:
            print("Error: couldn't add or update document info.", path, str(ex))
        self.doc_index_db.close()
        self.doc_index_db = None
        
    def add_doc_map(self, doc_ids: list[str], path: str):
        filename = os.path.basename(path)
        self.openDb()
        c = self.doc_index_db.cursor()
        ids=';'.join(doc_ids)
        try:
            mtime_timestamp = int(os.path.getmtime(path))
            c.execute(
                "INSERT OR REPLACE INTO document_map (id, path, filename, lastModified) VALUES (?, ?, ?, ?)",
                (ids, path, filename, mtime_timestamp)
            )
            self.doc_index_db.commit()
        except Exception as ex:
            print("Error: couldn't add or update document info.", path, str(ex))
        self.doc_index_db.close()
        self.doc_index_db = None
            
    def update_doc_info(self, path: str):
        filename = os.path.basename(path)
        self.openDb()
        c = self.doc_index_db.cursor()
        try:
            mtime_timestamp = int(os.path.getmtime(path))
            c.execute(
                "UPDATE document_map set lastModified=? WHERE path=?",
                (mtime_timestamp,filename)
            )
            self.doc_index_db.commit()
        except Exception as ex:
            print("Error: couldn't update document info.", path, str(ex))
        self.doc_index_db.close()
        self.doc_index_db = None

    def get_ids_by_path(self, path: str):
        self.openDb()
        c = self.doc_index_db.cursor()
        c.execute("SELECT id FROM document_map WHERE path = ?", (path,))
        res = c.fetchone()
        self.doc_index_db.close()
        self.doc_index_db = None
        if res:
            return res[0].split(";")
        return None

    def get_doc_mtime_by_path(self, path: str):
        self.openDb()
        c = self.doc_index_db.cursor()
        c.execute("SELECT lastModified FROM document_map WHERE path = ?", (path,))
        res = c.fetchone()
        self.doc_index_db.close()
        self.doc_index_db = None
        return res[0] if res else (None, None)

    def get_path_by_id(self, doc_id: str):
        self.openDb()
        c = self.doc_index_db.cursor()
        c.execute("SELECT path FROM document_map WHERE id = ?", (doc_id,))
        res = c.fetchone()
        self.doc_index_db.close()
        self.doc_index_db = None
        return res[0] if res else None

    def delete_parent_document(self, doc_id: str):
        """
        完全删除一个父文档及其所有子块
        
        Args:
            doc_id: 要删除的父文档ID
        """
        # 1. 从 docstore 删除父文档
        self.doc_store.mdelete([doc_id])
        
        # 2. 从 vectorstore 删除所有引用该父文档的子块
        # 方法：通过元数据过滤，删除所有 parent_id == doc_id 的向量
        
        # 针对 Chroma 的实现
        if hasattr(self.vector_store, '_collection'):
            # Chroma 支持通过 where 条件删除
            self.vector_store._collection.delete(
                where={"parent_id": doc_id}
            )
        else:
            # 通用方法：查询所有匹配的子块ID然后删除
            # 注意：这会查询所有文档，效率较低，仅作为示例
            all_results = self.vector_store.similarity_search(
                "",  # 空查询可能会返回所有结果，但取决于实现
                k=1000  # 设定一个较大的值
            )
            ids_to_delete = []
            for doc in all_results:
                if doc.metadata.get("parent_id") == doc_id:
                    # 需要获取向量的ID，这取决于你的vectorstore实现
                    # 对于Chroma，可以这样获取
                    pass
            
            # 或者使用vectorstore的delete方法（如果支持）
            # self.vectorstore.delete(ids=ids_to_delete)
        
        print(f"已删除文档 {doc_id} 及其所有子块")


    # 更好的 Chroma 专用实现
    def delete_parent_document_chroma(self, doc_id: str):
        """针对 Chroma 的完整删除实现"""
        
        # 1. 从 docstore 删除
        self.doc_store.mdelete([doc_id])
        
        # 2. 从 vectorstore (Chroma) 删除所有子块
        # Chroma 支持通过 metadata 过滤删除
        self.vector_store._collection.delete(
            where={"parent_id": doc_id}
        )
        
        print(f"✅ 已删除文档 {doc_id} 及其所有子块")
    
    def delete_doc_by_path(self, path: str):
        doc_ids = self.get_ids_by_path(path)
        if not doc_ids:
            print("⚠️ 文件未在库中")
            return None

        print("delete_doc_by_path",doc_ids)
        #idlist = doc_ids.split(";")
        self.openDb()
        c = self.doc_index_db.cursor()
        c.execute("DELETE FROM document_map WHERE path = ?", (path,))
        self.doc_index_db.commit()

        # 同步删除向量库 + 父文档
        #self.vector_store.delete(ids=doc_ids)
        #self.doc_store.delete(doc_id)
        #print(f"🗑️ Record deleted {file_path}. ID = {doc_ids}")
        for id in doc_ids:
            self.delete_parent_document(id)
        self.doc_index_db.close()
        self.doc_index_db = None
        return doc_ids

    def list_all_documents(self):
        self.openDb()
        c = self.doc_index_db.cursor()
        c.execute("SELECT id, path, filename FROM document_map")
        rows = c.fetchall()
        self.doc_index_db.close()
        self.doc_index_db = None
        return rows

    def clear_all_doc_map(self):
        self.openDb()
        c = self.doc_index_db.cursor()
        c.execute("DELETE FROM document_map")
        self.doc_index_db.commit()
        self.doc_index_db.close()
        self.doc_index_db = None

        # 清空向量库
        self.vector_store.delete_collection()
        self.vector_store = Chroma(
            embedding_function=self.embedding_model,
            persist_directory=VECTOR_DIR,
            collection_name=self.id)

        # 清空 docstore
        for key in self.doc_store.yield_keys():
            self.doc_store.delete(key)

        print("🗑️ All records deleted.")
