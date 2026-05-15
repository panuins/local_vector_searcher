# Local vector searcher
Search local note file using vector match.

# Requirements
python >= 3.12
ollama(recommend)
vector model bge-m3 installed by ollama(recommend)

# Init develop environment
```
git clone git@github.com:panuins/local_vector_searcher.git
cd local_vector_searcher
python -m venv .venv
pip install -r requirements.txt

.\.venv\Scripts\Activate.ps1   #power shell
source .venv/bin/activate      #bash
```

# Write .venv file
- Copy .venv_example file to .venv. 
- Edit .venv file.
```
# api key of chat model specified.
OPENAI_API_KEY=xxxxxxxx
# base url of chat model.
OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
# base url of vector model. recommand for local model.
VECTOR_BASE_URL="http://localhost:11434"
# which chat model you want to use.
CHAT_MODEL=qwen3.6-flash
# which vector model you want to use.
VECTOR_MODEL=bge-m3
```