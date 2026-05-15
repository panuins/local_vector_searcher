from bs4 import BeautifulSoup
import re
# ---------------------- 文件内容清洗工具类 ----------------------
class FileCleaner:
    @staticmethod
    def clean_markdown(content):
        """清洗MD：移除链接、移除图片"""
        # 1. 移除图片![...](...)
        content = re.sub(r'!\[.*?\]\(.*?\)', '', content)
        # 2. 链接转为纯文本 [text](url) → text
        content = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', content)
        return content.strip()

    @staticmethod
    def clean_html(content):
        """清洗HTML：移除注释、style/css、图片、链接"""
        # 1. 移除 HTML 注释 <!-- ... -->
        content = re.sub(r'<!--.*?-->', '', content, flags=re.DOTALL)
        # 2. 移除 <style> 标签及内容
        content = re.sub(r'<style.*?>.*?</style>', '', content, flags=re.DOTALL | re.IGNORECASE)
        # 3. 移除 <script> 标签（可选，更干净）
        content = re.sub(r'<script.*?>.*?</script>', '', content, flags=re.DOTALL | re.IGNORECASE)
        # 4. 移除图片 <img ...>
        content = re.sub(r'<img.*?>', '', content, flags=re.IGNORECASE)
        # 5. 移除 <a> 标签保留文字 <a href="..">text</a> → text
        content = re.sub(r'<a.*?>(.*?)</a>', r'\1', content, flags=re.IGNORECASE | re.DOTALL)
        # 6. 移除所有HTML标签，只保留纯文本
        
        soup = BeautifulSoup(content, 'html.parser')
        content = soup.get_text()
        # 7. 清理多余空行空格
        content = re.sub(r'\n+', '\n', content)
        content = re.sub(r' +', ' ', content)
        return content.strip()
        
    @staticmethod
    def clean_markdown_docs(docs):
        """清洗MD：移除链接、移除图片"""
        for doc in docs:
            doc.page_content = FileCleaner.clean_markdown(doc.page_content)

    @staticmethod
    def clean_html_docs(docs):
        """清洗MD：移除链接、移除图片"""
        for doc in docs:
            doc.page_content = FileCleaner.clean_html(doc.page_content)
