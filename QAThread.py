# LangChain 核心模块
from langchain_community.document_loaders import TextLoader, UnstructuredMarkdownLoader
from langchain_core.output_parsers import StrOutputParser   # 字符串输出解析器
from langchain_core.runnables import RunnableParallel  # 可运行的映射
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
import prompts
from langchain_core.documents import Document

from typing import Union, Optional
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from pathlib import Path
import urllib.parse
import os
import models
import re

def replace_template(text, mapping):
    """使用 {key} 占位符风格"""
    # 简单实现
    for key, value in mapping.items():
        text = text.replace(f'{{{key}}}', value)
    return text

# 或使用 format_map（更安全）
def replace_template_safe(text, mapping):
    try:
        return text.format_map(mapping)
    except KeyError as e:
        print(f'replace_template_safe 缺少键: {e}')
        return text

def convert_source_to_file_url(
    document: Document, 
    base_dir: str
) -> str:
    """
    将LangChain Document对象的source路径转换为file:///协议的绝对路径URL
    
    Args:
        document: LangChain Document对象
        base_dir: 基础目录路径（本地路径），用于解析相对路径
    
    Returns:
        以file:///开头的绝对路径URL字符串
    
    Examples:
        >>> # source是绝对路径
        >>> doc = Document(metadata={"source": "/home/user/docs/api/guide.md"})
        >>> url = convert_source_to_file_url(doc, "/home/user/docs")
        >>> print(url)
        "file:///home/user/docs/api/guide.md"
        
        >>> # source是相对路径
        >>> doc = Document(metadata={"source": "api/guide.md"})
        >>> url = convert_source_to_file_url(doc, "/home/user/docs")
        >>> print(url)
        "file:///home/user/docs/api/guide.md"
        
        >>> # Windows路径
        >>> doc = Document(metadata={"source": "docs/readme.txt"})
        >>> url = convert_source_to_file_url(doc, "C:\\Users\\user")
        >>> print(url)
        "file:///C:/Users/user/docs/readme.txt"
    """
    # 获取原始source路径
    source_path = document.metadata.get("source", "")
    
    if not source_path:
        # 如果没有source，返回默认值
        return "file:///"
    
    # 将base_dir转换为绝对路径
    base_dir = os.path.abspath(base_dir)
    
    # 判断source是绝对路径还是相对路径
    if os.path.isabs(source_path):
        # 如果是绝对路径，直接使用
        abs_path = os.path.abspath(source_path)
    else:
        # 如果是相对路径，基于base_dir解析
        abs_path = os.path.abspath(os.path.join(base_dir, source_path))
    
    # 统一使用正斜杠作为路径分隔符
    abs_path_normalized = abs_path.replace('\\', '/')
    
    # 判断是否是Windows路径（包含盘符）
    is_windows_path = False
    if len(abs_path_normalized) >= 2 and abs_path_normalized[1] == ':':
        is_windows_path = True
        # 提取盘符和路径
        drive = abs_path_normalized[:2]  # 例如 "C:"
        path_without_drive = abs_path_normalized[2:]  # 去掉盘符
        # 确保路径以斜杠开头
        if not path_without_drive.startswith('/'):
            path_without_drive = '/' + path_without_drive
        # 对路径部分进行URL编码
        path_parts = path_without_drive.split('/')
        encoded_parts = [urllib.parse.quote(part) for part in path_parts if part]
        encoded_path = '/' + '/'.join(encoded_parts)
        # 重新构建，保留盘符
        encoded_abs_path = drive + encoded_path
    else:
        # Unix/Linux路径
        path_parts = abs_path_normalized.split('/')
        encoded_parts = [urllib.parse.quote(part) for part in path_parts if part]
        encoded_abs_path = '/' + '/'.join(encoded_parts)
    
    # 构建file:/// URL
    if is_windows_path:
        # Windows: file:///C:/path
        file_url = f"file:///{encoded_abs_path}"
    else:
        # Unix: file:///path
        file_url = f"file:///{encoded_abs_path}"
    
    return file_url



class QAThread(QThread):
    """问答后台线程"""
    answer = pyqtSignal(str)
    def __init__(self, query, retriever, base_dir):
        super().__init__()
        self.query = query
        self.retriever = retriever
        self.base_dir = base_dir
    def run(self):
        doc_name_map = {}
        if True:
            # 构建检索问答链
            client = models.get_chat_model()
            # 生成问题回答链
            # retriever.invoke将上面对摘要进行检索，但是通过关联ID获得原始文档，最终返回原始文档的过程全部都包含完成了

            # 生成问题回答
            retrieved_docs = self.retriever.invoke(self.query) 
            print("/n-------------检索到的文档--------------")
            #print(retrieved_docs)
            if len(retrieved_docs) == 0:
                self.answer.emit("未找到合适的文档")
                return
            retrieved_doc_text = ""
            sources = []
            source_links = []
            for idx, doc in enumerate(retrieved_docs, 1):
                print("qathread: retrieved doc:",idx, doc)
                file_name = f"参考文档{idx}_reference"
                doc_name_map[file_name]=doc
                retrieved_doc_text = retrieved_doc_text + prompts.reference_doc.format(filename=file_name, content=doc.page_content)
            print("-------------回答--------------")
            prompt =  ChatPromptTemplate.from_template(prompts.answer_instructions) 
            chain = RunnableParallel({
                "docs": lambda x: x["docs"],
                "question": lambda x: x["question"]
            }) | prompt | client
            llm_answer = chain.invoke({"question": self.query, "docs":retrieved_doc_text})
            print(llm_answer)
            # retriever.invoke(query)  1.向量数据库中检索摘要向量   2.匹配对应的原始文档并返回
            #for doc in llm_answer["source_documents"]:
            #    fp = doc.metadata['source']
            #    if fp not in sources:
            #        sources.append(fp)
            #        source_links.append(f'<a href="{fp}">{os.path.basename(fp)}</a>')
            reply_content = llm_answer.content
            for key, value in doc_name_map.items():
                if key in reply_content:
                    url = convert_source_to_file_url(value,self.base_dir)
                    link_text = f'<a href="{url}">{os.path.basename(value.metadata.get("source", ""))}</a>'
                    reply_content = reply_content.replace(key, link_text)
                    source_links.append(link_text)
            final = f"🤖 回答：<br>{reply_content}<br><br>📄 参考文件：{'<br>'.join(source_links)}"
            self.answer.emit(final)
        # except Exception as ex:
            # self.answer.emit(f"问答失败：{str(ex)}")
