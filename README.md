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

原始语料、切片、索引和 `.env` 都由 [.gitignore](.gitignore) 忽略。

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

## 其他模块与内部接口

| 文件 | 如何使用 |
| --- | --- |
| [`config.py`](config.py) | 切片入口读取 `CORPUS_PATH` 和 `JSONL_PATH`，建库和查询共用 `SQLITE_PATH`、`QDRANT_PATH`。|
| [`rag/session.py`](rag/session.py) | 用 `with open_session():` 打开一套索引并复用 Qdrant 客户端。SQLite 在查询时打开只读连接。接入后端时，将会话的生命周期放在服务启动到关闭之间。|
| [`rag/embeddings.py`](rag/embeddings.py) | `EmbeddingClient.from_environment().embed(texts)` 读取 `.env` 并为一批字符串返回对应的向量。建库和 dense 查询共用这个客户端接口。|
| [`rag/fts5_store.py`](rag/fts5_store.py) | 在 SQLite 连接上调用 `initialize(connection)` 建表，再用 `upsert(connection, rows, tokenizer)` 写入 `(chunk_id, text)`。`search(connection, query, tokenizer, top_k)` 返回 ID 和相关性分数。|
| [`rag/qdrant_store.py`](rag/qdrant_store.py) | 在 Qdrant 客户端上调用 `initialize(client, size, model)` 建集合或校验配置。`upsert(client, rows)` 写入 `(chunk_id, vector, payload)`。`search()` 查相似向量，`retrieve_payloads()` 按 ID 取正文和元数据。|
| [`rag/retriever.py`](rag/retriever.py) | 实现三种查询和 RRF。业务代码通过 `from rag import dense_search, sparse_search, hybrid_search` 调用。|
