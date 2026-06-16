


answer_instructions = """根据给出的文档回答用户的问题
# 要求
-- 仅根据下面给出的内容回答，不要编造，如果没有合适的内容，请回复“未找到合适的文档”。
-- 对于你引用文档的部分，你需要加上文件名。

# 文档内容
{docs}

# 回答格式
html

# 用户问题
{question}
"""


reference_doc = """-- 文件名：{filename}
   文件内容：
   {content}
"""