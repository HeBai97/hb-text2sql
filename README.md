# text2sql-test

本项目提供一个完整的 Text2SQL 解决方案，包括：
- 智能表检索：精确匹配优先（表名/注释/列名）+ BM25 + 向量检索 + 重排序
- SQL 生成：基于 LLM 的自然语言转 SQL 查询（支持 DeepSeek、OpenAI 等）
- 全局 schema 内存缓存（进程内），避免重复扫描
- 简洁依赖，开箱可用

## 快速开始

1. 安装依赖：
```bash
pip install -r requirements.txt
```

2. 配置环境：创建 `.env` 文件并配置以下参数：

**必需配置：**
```env
# 数据库配置
DATABASE_URL=mysql+pymysql://user:password@localhost:3306/your_database?charset=utf8mb4

# LLM API 配置（支持 DeepSeek、OpenAI 等兼容 OpenAI API 的模型）
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat

# 阿里云 DashScope API 配置（可选，用于向量检索和重排）
DASHSCOPE_API_KEY=your_dashscope_api_key_here
```

**DeepSeek 配置示例：**
```env
LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

**OpenAI 配置示例：**
```env
LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

**可选配置：**
```env
# 数据库连接池配置
DB_POOL_SIZE=5
DB_MAX_OVERFLOW=10
DB_POOL_RECYCLE=1800
SQLALCHEMY_ECHO=0

# LLM 模型配置
LLM_MODEL=gpt-4o-mini

# 向量索引配置
VECTOR_INDEX_DIR=./vector_index
EMBEDDING_MODEL=text-embedding-v4
RERANK_MODEL=gte-rerank-v2
FORCE_REBUILD_VECTOR_INDEX=false
RERANK_SCORE_THRESHOLD=0.3
```

## 使用方法

### 1. 命令行交互式使用

直接运行脚本，根据提示输入查询问题：

```bash
python text2sql.py
```

示例输出：
```
================================================================================
Text2SQL 查询生成器 (基于 DeepSeek)
================================================================================

请输入您的查询问题: 查询所有的产品信息

2024-01-01 10:00:00 - __main__ - INFO - 正在初始化数据库服务...
2024-01-01 10:00:01 - __main__ - INFO - 正在获取数据库表结构...
2024-01-01 10:00:02 - __main__ - INFO - 找到 1 个相关表: ['products']
2024-01-01 10:00:03 - __main__ - INFO - 正在生成 SQL 查询...
2024-01-01 10:00:05 - __main__ - INFO - SQL 生成成功 (尝试次数: 1)

================================================================================
生成结果
================================================================================

用户提问: 查询所有的产品信息

相关表: products

生成的 SQL:
SELECT * FROM products

================================================================================
```

### 2. 代码集成使用

在你的代码中调用：

```python
from agent.text2sql.state.agent_state import AgentState
from service.database_service import DatabaseService
from text2sql import sql_generate

# 1) 初始化数据库服务
db_service = DatabaseService()

# 2) 构造初始状态（携带自然语言查询）
state: AgentState = {
    "user_query": "查看最近一周新增的用户数量",
    "db_info": {},
    "table_relationship": [],
    "attempts": 0
}

# 3) 获取与查询相关的表结构
state = db_service.get_table_schema(state)

# 4) 生成 SQL 查询
state = sql_generate(state)

# 5) 使用生成的 SQL
print(f"生成的 SQL: {state['generated_sql']}")
```

### 3. 仅使用表检索功能

如果只需要智能表检索，不需要 SQL 生成：

```python
from service.database_service import DatabaseService

# 1) 构造初始状态
state = {"user_query": "用户订单相关的表"}

# 2) 获取与查询相关的表结构
svc = DatabaseService()
state = svc.get_table_schema(state)

# 3) 读取筛选结果
db_info = state.get("db_info", {})
for table_name, info in db_info.items():
    print(f"表名: {table_name}")
    print(f"注释: {info.get('table_comment')}")
    print(f"字段: {list(info.get('columns', {}).keys())}")
    print("-" * 80)
```

## 技术架构

### 智能表检索流程

```
用户查询
   ↓
1. 精确匹配 → 若命中，直接返回
   ↓ 否则
2. BM25 关键词检索（Top-10）
   ↓
3. 向量语义检索（Top-10，可选）
   ↓
4. RRF 融合排序（BM25 + 向量）
   ↓
5. GTE-Rerank 重排序（Top-5，可选）
   ↓
最终返回最相关的数据库表
```

### SQL 生成流程

```
用户查询 + 表结构
   ↓
LLM (DeepSeek/OpenAI)
   ↓
生成 SQL 查询语句
```

## 设计说明

### 表检索策略
- **精确匹配**：优先命中表名、表注释、列名，阈值更高以确保精准
- **BM25 回退**：对文档（表名+注释+列名+列注释）打分，动态阈值 + 注释提权
- **向量检索**（可选）：使用 DashScope 向量化模型进行语义检索
- **重排序**（可选）：使用 GTE-Rerank 模型对候选表重新排序

### SQL 生成
- 基于 LangChain + LLM（DeepSeek/OpenAI）
- 支持多种数据库方言（默认 MySQL）
- 自动处理表关系和外键约束
- 生成优化的 SQL 查询语句

### 缓存策略
- 基于连接 URL 的进程内字典缓存
- 向量索引持久化存储，支持增量更新
- 适合 schema 不频繁变更的场景

## 常见问题

### 1. 如何使用其他 LLM 模型？

只需修改 `.env` 文件中的配置：
```env
# 使用 OpenAI
LLM_API_KEY=sk-xxxxxxxx
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini

# 使用 DeepSeek
LLM_API_KEY=sk-xxxxxxxx
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat

# 使用其他兼容 OpenAI API 的模型
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://your-api-endpoint.com/v1
LLM_MODEL=your-model-name
```

### 2. 向量检索和重排序是必需的吗？

不是必需的。如果不配置 `DASHSCOPE_API_KEY`，系统会自动降级为：
- 精确匹配 + BM25 检索（无需额外依赖）
- SQL 生成功能仍可正常使用

### 3. 支持哪些数据库？

目前主要支持 MySQL，但可以通过修改 `service/database_service.py` 中的 `_get_table_comment` 方法来支持其他数据库：
- PostgreSQL
- SQL Server
- Oracle
- SQLite

### 4. 如何提高 SQL 生成准确率？

1. **完善表注释和列注释**：在数据库中添加详细的注释信息
2. **使用更强大的模型**：如 GPT-4、DeepSeek-V3 等
3. **提供表关系信息**：在 `state` 中添加 `table_relationship` 字段
4. **调整重排序阈值**：修改 `RERANK_SCORE_THRESHOLD` 参数

## 备注

- 仅依赖 MySQL 的 `information_schema.tables` 以获取表注释；其他数据库可在 `service/database_service.py` 中调整 `_get_table_comment` 实现
- 若需禁用 BM25，只保留 `_filter_relevant_tables_by_exact` 的结果即可
- 向量索引文件存储在 `./vector_index` 目录下，包括 `schema.index` 和 `metadata.json`
