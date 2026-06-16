from langchain_community.document_loaders import TextLoader, UnstructuredMarkdownLoader
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import Any
from FileCleaner import FileCleaner
import StoreManager
import os
import models
import binascii
import faiss
import uuid

class LocalTextRetriever(ParentDocumentRetriever):
    
    def __init__(self,
                 vectorstore,
                 byte_store, # 文档存储对象
                 child_splitter, # 子文档分割器，子文档存储到向量数据库
                 parent_splitter,# 主文档分割器，主文档存储到内存中
                 search_kwargs):
        super().__init__(vectorstore=vectorstore,
                         byte_store=byte_store, # 文档存储对象
                         child_splitter=child_splitter, # 子文档分割器，子文档存储到向量数据库
                         parent_splitter=parent_splitter,# 主文档分割器，主文档存储到内存中
                         search_kwargs=search_kwargs)

    def add_documents(
        self,
        documents: list[Document],
        add_to_docstore: bool = True,  # noqa: FBT001,FBT002
        **kwargs: Any,
    ) -> None:
        docs, full_docs = self._split_docs_for_adding(
            documents=documents,
            add_to_docstore=add_to_docstore,
        )
        ids = []
        self.vectorstore.add_documents(docs, **kwargs)
        if add_to_docstore:
            self.docstore.mset(full_docs)
            for id,doc in full_docs:
                #print("add_documents:",id,doc)
                ids.append(id)
        return ids
