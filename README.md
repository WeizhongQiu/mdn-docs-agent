# MDN Docs Agent

将 MDN Markdown 文档切成 JSONL，建立 SQLite FTS5 关键词索引和 Qdrant Local 向量库。查询支持 dense, sparse 和 RRF 混合检索。

## 快速开始

所有命令都在仓库根目录运行。需要 `uv` 和 Python 3.12 或更高版本，Python 的 SQLite 构建需支持 FTS5。

```bash
uv sync --locked
```

把 MDN 语料放入 `data/raw/`，在 [`config.py`](config.py) 中选择要处理的目录。`CORPUS` 是相对于 `data/raw/` 的路径。

```python
CORPUS = "zh-cn/games"
```

建库和向量查询需要一个兼容 OpenAI Embeddings 接口的服务。在根目录 `.env` 中配置实际服务地址和模型，按服务要求设置 API key。

先切片，再手动建库。

```bash
uv run python -m data
uv run python -m rag
```

当 `CORPUS = "zh-cn/games"` 时，切片读取 `data/raw/zh-cn/games/`。

| 路径 | 用途 |
| --- | --- |
| `data/chunks/zh-cn-games.chunks.jsonl` | 切片输出和建库输入 |
| `data/indexes/zh-cn-games.fts5.sqlite3` | SQLite 数据库，保存 FTS5 倒排索引 |
| `data/indexes/zh-cn-games.qdrant/` | Qdrant Local 持久化目录，保存向量和切片正文 |

原始语料、切片、索引、Agent 会话数据库和 `.env` 都由 [.gitignore](.gitignore) 忽略。

## `data` 切片模块

[`data/__main__.py`](data/__main__.py) 是 `python -m data` 的入口。它递归读取 `index.md`，解析文首 YAML，按 Markdown 标题分节，再切分超长正文。每个切片占 JSONL 的一行，字段为 `chunk_id`、`source_path`、`title`、`heading_path`、`chunk_index` 和 `text`。`text` 保存 Markdown 正文。

| 参数 | 用法 |
| --- | --- |
| `--input` | 指定 Markdown 目录。省略时用 `CORPUS_PATH`，也可以传入 `zh-cn/games` 这样的语料相对路径。|
| `--output` | 指定输出 JSONL。省略时按输入目录命名，写入 `data/chunks/`。|
| `--source-root` | 指定 `source_path` 字段的相对路径基准。|
| `--chunk-size` | 目标切片长度，默认 1200 字符。|
| `--chunk-overlap` | 超长正文切片的目标重叠长度，默认 120 字符。|
| `--max-files` | 限制扫描的 Markdown 文件数，适合抽样。|

抽样导出时可以指定单独的文件名。

```bash
uv run python -m data --input zh-cn/games --max-files 20 --output data/chunks/zh-cn-games-sample.chunks.jsonl
```

## `rag` 建库模块

[`rag/__main__.py`](rag/__main__.py) 是 `python -m rag` 的入口。它逐行校验 JSONL 并分批处理。关键词索引使用正文，向量使用标题、章节路径和正文。SQLite 和 Qdrant 共用同一个 `chunk_id`。重复导入时按 ID 更新记录，完整导入后清理已从 JSONL 移除的切片。

| 参数 | 用法 |
| --- | --- |
| `--input` | 指定切片 JSONL。省略时读取 `JSONL_PATH`。|
| `--output-dir` | 指定两套索引的输出目录。默认使用 `data/indexes/`，文件名从 JSONL 文件名生成。|
| `--tokenizer` | 选择 `jieba` 或 `unicode61`。名称为 `zh-cn` 或以 `zh-cn-` 开头的语料默认用 `jieba` 预分词，其余默认用 `unicode61`。|
| `--batch-size` | 每次嵌入请求的切片数量，默认 32。|

```bash
uv run python -m rag --input data/chunks/zh-cn-games-sample.chunks.jsonl
```

`open_session()` 按 `CORPUS` 打开索引。正式查询使用和 `CORPUS` 对应的索引文件。再次为同一语料建库前，先关闭正在使用其 Qdrant 目录的查询会话。

## `rag` 查询模块

[`rag/__init__.py`](rag/__init__.py) 公开 `open_session()` 和三个检索函数。先开启会话，再调用任意检索入口。

```python
from rag import dense_search, hybrid_search, open_session, sparse_search

with open_session():
    dense_hits = dense_search("浏览器游戏的游戏循环", top_k=5)
    sparse_hits = sparse_search("游戏循环", top_k=5)
    hybrid_hits = hybrid_search("浏览器游戏的游戏循环", top_k=5)

for hit in hybrid_hits:
    payload = hit["payload"] or {}
    print(hit["score"], payload.get("title"), payload.get("source_path"))
```

| 函数 | 用法 |
| --- | --- |
| `dense_search(query, top_k=10)` | 请求查询向量，按余弦相似度返回 Qdrant 命中。查询使用和建库相同的嵌入模型。|
| `sparse_search(query, top_k=10, tokenizer=None)` | 用 SQLite FTS5 做 BM25 排名，然后从 Qdrant 取回原始切片。建库时显式指定了分词器，查询时也传相同的 `tokenizer`。|
| `hybrid_search(query, top_k=10, candidate_k=None, rrf_k=60, tokenizer=None)` | 分别召回 dense 和 sparse 结果，按 `chunk_id` 用 RRF 合并。默认每路召回 `3 * top_k` 条候选。|

三种函数都返回按相关性排序的列表，每条包含 `chunk_id`、`score` 和 `payload`。取到 `payload` 时，`text` 是原始切片正文，`heading_path` 和 `source_path` 可用于定位来源。

## `agent` 问答模块

Agent 由 LangGraph 的 `StateGraph` 驱动。路由节点选择检索、直接回复、追问或拒答。检索节点调用 `hybrid_search()`，证据判断节点根据切片正文决定能否作答。证据不足时默认允许改写查询并重新检索一次。答案的来源取自实际命中的切片。

在根目录 `.env` 填写 DeepSeek API key。聊天使用 LangChain 的 `ChatDeepSeek`。向量检索仍使用建库时的嵌入模型，请同时配置原有的 `EMBEDDING_*`。

```dotenv
DEEPSEEK_API_BASE=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_API_KEY=
```

后端在服务生命周期内复用一个 RAG 会话和一个 [`MDNAgent`](agent/workflow.py) 实例。每段对话使用唯一的 `conversation_id`，后续追问沿用该 ID。

```python
from agent import MDNAgent
from rag import open_session

with open_session(), MDNAgent() as agent:
    reply = agent.answer("浏览器游戏的游戏循环如何实现？", conversation_id="example")
    follow_up = agent.answer("那怎么暂停？", conversation_id="example")
    turns = agent.get_history("example", limit=20)
```

| 接口 | 用法 |
| --- | --- |
| `agent.answer(question, conversation_id=...)` | 使用当前会话记忆作答，成功结束后保存这一轮。返回 `decision`、`text` 和 `sources`，其中 `decision` 表示回答、追问或拒答。 |
| `agent.get_history(conversation_id, limit=None)` | 按会话轮次读取已保存的问答。传入 `limit` 时返回最近几轮。每轮包含会话内的轮次 `id`、`question`、`reply` 和 UTC 时间 `created_at`。 |
| `ConversationStore().get_history(conversation_id)` | 直接读取 SQLite 中的对话历史。 |

LangGraph 的 `SqliteSaver` 以 `conversation_id` 作为 `thread_id`，保存最近几轮的 `MessagesState`。`MDNAgent()` 的 `history_turns` 默认为 6。`SqliteStore` 保存每轮完整问答、决策和引用，供后端读取历史。

两者共用 `AGENT_DB_PATH` 指定的 SQLite 文件，默认位于 `data/agent/conversations.sqlite3`。服务重启后，用原来的 `conversation_id` 继续对话。

## `backend` HTTP API

建好当前语料的索引并填写根目录 `.env` 中的 `DEEPSEEK_API_KEY` 后，在仓库根目录启动 FastAPI。

```bash
uv run uvicorn backend.main:app --workers 1
```

Qdrant Local 的持久化目录由同一个进程打开，因此服务使用一个 worker。FastAPI 在启动时打开 RAG 会话和 Agent，关闭服务时释放连接。启动后可以从 [Swagger UI](http://127.0.0.1:8000/docs) 调用接口。

| 方法和路径 | 用法 |
| --- | --- |
| `GET /health` | 返回服务状态。 |
| `POST /api/chat` | JSON 请求包含 `question` 和可选的 `conversation_id`。省略 ID、传 `null` 或传空字符串时，服务创建新对话并返回生成的 ID。传已有 ID 时继续该对话，传未知 ID 时返回 `404`。响应还包含 `decision`、`text` 和 `sources`。 |
| `GET /api/history` | 查询参数为 `conversation_id` 和可选的 `limit`。返回该会话中已完成的问答，顺序由旧到新。 |
| `GET /api/source` | 用问答返回的 `source_path` 读取 `data/raw/` 中对应文档的标题和 Markdown 正文。 |

```bash
curl http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"浏览器游戏的游戏循环如何实现？","conversation_id":""}'
```

追问时在请求体带上响应中的 `conversation_id`。读取历史时，将同一个 ID 传给 `GET /api/history`。

## `frontend` 聊天页面

### 通过 FastAPI 提供页面

在仓库根目录构建前端并启动 FastAPI。

```bash
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend build
uv run uvicorn backend.main:app --workers 1
```

打开 [聊天页面](http://127.0.0.1:8000/)。FastAPI 直接提供 `frontend/dist/` 中的构建产物，页面和 `/api` 共用端口 8000。每次修改前端后重新构建即可更新页面。

### 前端开发

先启动后端，再在另一个终端启动 Vite。

```bash
cd frontend
pnpm install
pnpm dev
```

打开 [Vite 开发页面](http://localhost:5173)。Vite 将 `/api` 请求转发给本机 `127.0.0.1:8000` 的 FastAPI。

浏览器记住当前对话的 ID，刷新后从后端恢复历史。点击「新对话」开启另一段对话。回答由 `markdown-it` 渲染。每条回答按文件路径列出来源，同一文档只出现一次。点击来源标题，可在弹窗中阅读本地文档的 Markdown 正文。

## 其他模块与内部接口

| 文件 | 如何使用 |
| --- | --- |
| [`config.py`](config.py) | 切片入口读取 `CORPUS_PATH` 和 `JSONL_PATH`，建库和查询共用 `SQLITE_PATH`、`QDRANT_PATH`。|
| [`rag/session.py`](rag/session.py) | 用 `with open_session():` 打开一套索引并复用 Qdrant 客户端。SQLite 在查询时打开只读连接。接入后端时，将会话的生命周期放在服务启动到关闭之间。|
| [`rag/embeddings.py`](rag/embeddings.py) | `EmbeddingClient.from_environment().embed(texts)` 读取 `.env` 并为一批字符串返回对应的向量。建库和 dense 查询共用这个客户端接口。|
| [`rag/fts5_store.py`](rag/fts5_store.py) | 在 SQLite 连接上调用 `initialize(connection)` 建表，再用 `upsert(connection, rows, tokenizer)` 写入 `(chunk_id, text)`。`search(connection, query, tokenizer, top_k)` 返回 ID 和相关性分数。|
| [`rag/qdrant_store.py`](rag/qdrant_store.py) | 在 Qdrant 客户端上调用 `initialize(client, size, model)` 建集合或校验配置。`upsert(client, rows)` 写入 `(chunk_id, vector, payload)`。`search()` 查相似向量，`retrieve_payloads()` 按 ID 取正文和元数据。|
| [`rag/retriever.py`](rag/retriever.py) | 实现三种查询和 RRF。业务代码通过 `from rag import dense_search, sparse_search, hybrid_search` 调用。|
| [`agent/chat.py`](agent/chat.py) | `create_chat_model()` 读取 `DEEPSEEK_*` 配置并创建 `ChatDeepSeek`。|
| [`agent/memory.py`](agent/memory.py) | 用 LangChain 的 `trim_messages()` 更新 LangGraph message state 中的最近对话。|
| [`agent/storage.py`](agent/storage.py) | 打开 LangGraph 的 `SqliteSaver` 和 `SqliteStore`，按已提交的会话轮次读取历史。|
| [`agent/workflow.py`](agent/workflow.py) | `MDNAgent.answer()` 调用已编译的 LangGraph。可用 `agent.graph.get_graph().draw_mermaid()` 查看节点和分支。|
