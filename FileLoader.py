from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader
from langchain_community.document_loaders import TextLoader, UnstructuredMarkdownLoader
#from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from FileCleaner import FileCleaner
import chardet
import StoreManager
import os

def detect_encodings(file_path):
    detector = chardet.UniversalDetector()
    # 以二进制模式打开文件
    with open(file_path, 'rb') as f:
        for line in f:
            detector.feed(line)
            # 如果检测器已经完成判断，提前结束循环
            if detector.done:
                break
    detector.close()

    # 获取最终检测结果
    result = detector.result
    return result["encoding"]

def load_file(file_path):
    loaded_docs = None
    ext = os.path.splitext(file_path)[1].lower()
    cleaner = FileCleaner()
    try:
        if ext == ".pdf":
            loader = OpenDataLoaderPDFLoader(
                file_path=[file_path],  # pdf文件路径format="markdown",  # 格式
                quiet=True,  # 是否静默
                use_struct_tree=True,  # 是否使用结构树
                split_pages=False,  # 是否分页
                sanitize=True,  # 是否清洗数据
            )
            return loader.load()
        elif ext == ".md":
            encoding = detect_encodings(file_path)
            loader = TextLoader(file_path, encoding=encoding, autodetect_encoding=True)
            loaded_docs = loader.load()
            cleaner.clean_markdown_docs(loaded_docs)
        elif ext == ".html" or ext == ".htm":
            encoding = detect_encodings(file_path)
            loader = TextLoader(file_path, encoding=encoding, autodetect_encoding=True)
            loaded_docs = loader.load()
            cleaner.clean_html_docs(loaded_docs)
        else:
            encoding = detect_encodings(file_path)
            loader = TextLoader(file_path, encoding=encoding, autodetect_encoding=True)
            loaded_docs = loader.load()
    except Exception as ex:
        print("Load file",file_path,"failed.",ex)
        return ""
    return loaded_docs
