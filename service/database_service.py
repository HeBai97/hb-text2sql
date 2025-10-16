import json
import os
import hashlib
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="jieba")
import logging
import re
from typing import Dict, List, Any, Optional, Tuple

import jieba
from dotenv import load_dotenv
from sqlalchemy.inspection import inspect
from sqlalchemy.sql.expression import text
from rank_bm25 import BM25Okapi

# 可选依赖：FAISS 与 DashScope（若不可用则自动降级）
try:
    import numpy as np  # type: ignore
    import faiss  # type: ignore
except Exception:  # pragma: no cover - 运行环境可能未安装
    np = None  # type: ignore
    faiss = None  # type: ignore

try:
    from dashscope import TextEmbedding, TextReRank  # type: ignore
except Exception:  # pragma: no cover - 运行环境可能未安装
    TextEmbedding = None  # type: ignore
    TextReRank = None  # type: ignore

# 可选：直接使用 dashscope 全局对象以注入 api_key
try:
    import dashscope as _dashscope  # type: ignore
except Exception:  # pragma: no cover
    _dashscope = None  # type: ignore

from agent.text2sql.state.agent_state import AgentState, ExecutionResult
from model.db_connection_pool import get_db_pool


logger = logging.getLogger(__name__)

db_pool = get_db_pool()

# 全局 schema 缓存：key 为连接 URL 字符串，value 为 {table_name: info}
_SCHEMA_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}

"""
用户查询
   ↓
1. 精确匹配 → 若命中，直接返回
   ↓ 否则
2. BM25 关键词检索（Top-10）
   ↓
3. 向量语义检索（Top-10）
   ↓
4. RRF 融合排序（BM25 + 向量）
   ↓
5. GTE-Rerank 重排序（Top-5）
   ↓
最终返回最相关的数据库表
"""
class DatabaseService:
    def __init__(self) -> None:
        # 加载 .env 文件中的环境变量（若存在）
        load_dotenv()
        self._engine = db_pool.get_engine()
        # 向量索引/重排配置
        self._vector_dir = Path(os.getenv("VECTOR_INDEX_DIR", "./vector_index"))
        self._vector_index_path = self._vector_dir / "schema.index"
        self._vector_meta_path = self._vector_dir / "metadata.json"
        self._embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
        self._rerank_model = os.getenv("RERANK_MODEL", "gte-rerank-v2")
        self._force_rebuild_vector = str(os.getenv("FORCE_REBUILD_VECTOR_INDEX", "false")).lower() in {"1", "true", "yes"}

        # DashScope API Key 注入（优先使用环境变量，其次文件路径）
        if _dashscope is not None:
            api_key = os.getenv("DASHSCOPE_API_KEY")
            api_key_file = os.getenv("DASHSCOPE_API_KEY_FILE_PATH")
            try:
                if api_key:
                    _dashscope.api_key = api_key  # type: ignore
                elif api_key_file:
                    _dashscope.api_key_file_path = api_key_file  # type: ignore
            except Exception as e:
                logger.warning(f"配置 DashScope API Key 失败: {e}")

        # 运行态：向量检索所需对象
        self._faiss_index = None  # type: ignore
        self._index_table_names: List[str] = []
        self._embed_dim: Optional[int] = None

    # ---------- schema 提取与缓存 ----------
    def _get_all_table_info(self) -> Dict[str, Dict[str, Any]]:
        url_key = str(self._engine.url)
        if url_key in _SCHEMA_CACHE:
            return _SCHEMA_CACHE[url_key]

        inspector = inspect(self._engine)
        table_info: Dict[str, Dict[str, Any]] = {}

        for table_name in inspector.get_table_names():
            try:
                columns: Dict[str, Dict[str, Any]] = {}
                for col in inspector.get_columns(table_name):
                    # 有些方言可能没有 comment 字段，统一兜底
                    comment = str(col.get("comment") or "")
                    columns[col["name"]] = {
                        "type": str(col.get("type")),
                        "comment": comment,
                    }

                foreign_keys = [
                    f"{fk['constrained_columns'][0]} -> {fk['referred_table']}.{fk['referred_columns'][0]}"
                    for fk in inspector.get_foreign_keys(table_name)
                    if fk.get("constrained_columns") and fk.get("referred_columns")
                ]

                table_comment = self._get_table_comment(table_name)

                table_info[table_name] = {
                    "columns": columns,
                    "foreign_keys": foreign_keys,
                    "table_comment": table_comment,
                }
            except Exception as e:
                logger.warning(f"读取表 {table_name} 结构失败: {e}")

        _SCHEMA_CACHE[url_key] = table_info
        logger.info(f"成功加载 {len(table_info)} 张表的 schema 信息")
        return table_info

    def _get_table_comment(self, table_name: str) -> str:
        try:
            query = text(
                """
                SELECT table_comment 
                FROM information_schema.tables 
                WHERE table_schema = DATABASE() 
                  AND table_name = :table_name;
                """
            )
            with self._engine.connect() as conn:
                result = conn.execute(query, {"table_name": table_name})
                row = result.fetchone()
                return row[0].strip() if row and row[0] else ""
        except Exception as e:
            logger.warning(f"无法获取表 {table_name} 的注释: {e}")
            return ""

    # ---------- schema 指纹与索引持久化 ----------
    @staticmethod
    def _generate_schema_fingerprint(table_info: Dict[str, Dict[str, Any]]) -> str:
        fingerprint_data: Dict[str, Any] = {}
        for table_name, info in table_info.items():
            columns = info.get("columns", {})
            columns_repr = [f"{col_name}:{(col_info or {}).get('comment', '')}" for col_name, col_info in columns.items()]
            columns_repr.sort()
            fingerprint_data[table_name] = {
                "comment": info.get("table_comment", ""),
                "columns": columns_repr,
            }
        json_str = json.dumps(fingerprint_data, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(json_str.encode("utf-8")).hexdigest()

    def _save_vector_index(self, vectors: "np.ndarray", table_names: List[str], fingerprint: str) -> None:  # type: ignore
        if faiss is None or np is None:
            return
        self._vector_dir.mkdir(parents=True, exist_ok=True)
        # 归一化并用内积索引（等价 cosine 相似度）
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(self._vector_index_path))
        meta = {
            "table_names": table_names,
            "fingerprint": fingerprint,
            "dim": int(vectors.shape[1]),
            "model": self._embedding_model,
        }
        with self._vector_meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def _load_vector_index(self) -> bool:
        if faiss is None or np is None:
            return False
        if not self._vector_index_path.exists() or not self._vector_meta_path.exists():
            return False
        try:
            index = faiss.read_index(str(self._vector_index_path))
            with self._vector_meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            self._faiss_index = index
            self._index_table_names = list(meta.get("table_names", []))
            self._embed_dim = int(meta.get("dim")) if meta.get("dim") is not None else None
            return True
        except Exception as e:
            logger.warning(f"加载向量索引失败，忽略向量检索: {e}")
            return False

    def _embed_texts(self, texts: List[str]) -> Optional["np.ndarray"]:  # type: ignore
        if np is None:
            logger.info("未安装 numpy，跳过向量检索")
            return None
        if TextEmbedding is None:
            logger.info("未安装 DashScope SDK 或未可用，跳过向量检索")
            return None
        try:
            # DashScope 支持批量输入：这里做分批与重试
            def _batched(lst: List[str], batch_size: int) -> List[List[str]]:
                return [lst[i:i + batch_size] for i in range(0, len(lst), batch_size)]

            def _call_with_retry(payload: List[str], max_retries: int = 3) -> Any:
                delay = 0.5
                last_exc: Optional[Exception] = None
                for attempt in range(max_retries):
                    try:
                        return TextEmbedding.call(model=self._embedding_model, input=payload)
                    except Exception as e:
                        last_exc = e
                        if attempt < max_retries - 1:
                            import time
                            time.sleep(delay)
                            delay *= 2
                        else:
                            raise last_exc

            resp_list: List[Any] = []
            for chunk in _batched(texts, batch_size=32):
                resp = _call_with_retry(chunk)
                resp_list.append(resp)

            def _ensure_dict(obj: Any) -> Optional[Dict[str, Any]]:
                if isinstance(obj, dict):
                    return obj
                # 对象转字典的常见方式
                if hasattr(obj, "to_dict"):
                    try:
                        return obj.to_dict()  # type: ignore
                    except Exception:
                        pass
                # 有些 SDK 响应可直接 json 序列化
                try:
                    return json.loads(str(obj))  # type: ignore
                except Exception:
                    return None

            embeddings: List[List[float]] = []

            def _collect_from_response(single_resp: Any) -> None:
                # 优先尝试对象属性访问
                output_obj = getattr(single_resp, "output", None)
                if output_obj is not None:
                    if isinstance(output_obj, dict):
                        candidates = output_obj.get("embeddings") or output_obj.get("results")
                    else:
                        candidates = getattr(output_obj, "embeddings", None) or getattr(output_obj, "results", None)
                    if candidates is not None:
                        for item in candidates:
                            if isinstance(item, dict):
                                vec = item.get("embedding") or item.get("output") or item.get("vector")
                            else:
                                vec = getattr(item, "embedding", None) or getattr(item, "output", None) or getattr(item, "vector", None)
                            if vec is not None:
                                embeddings.append(vec)  # type: ignore
                        return

                # 次优：尝试 resp.data（部分 SDK/OpenAI 风格）
                data_obj = getattr(single_resp, "data", None)
                if data_obj is not None:
                    for item in data_obj:
                        if isinstance(item, dict):
                            vec = item.get("embedding") or item.get("output") or item.get("vector")
                        else:
                            vec = getattr(item, "embedding", None) or getattr(item, "output", None) or getattr(item, "vector", None)
                        if vec is not None:
                            embeddings.append(vec)  # type: ignore
                    return

                # 兜底：将响应整体视作字典解析
                resp_dict = _ensure_dict(single_resp)
                if resp_dict is not None:
                    out = resp_dict.get("output") or resp_dict
                    candidates = out.get("embeddings") or out.get("results") or resp_dict.get("data") or []
                    for item in candidates:
                        if isinstance(item, dict):
                            vec = item.get("embedding") or item.get("output") or item.get("vector")
                            if vec is not None:
                                embeddings.append(vec)  # type: ignore

            for r in resp_list:
                _collect_from_response(r)

            if not embeddings:
                # 尝试错误码与信息，辅助定位
                code = getattr(resp, "code", None) or (resp.get("code") if isinstance(resp, dict) else None)  # type: ignore
                message = getattr(resp, "message", None) or (resp.get("message") if isinstance(resp, dict) else None)  # type: ignore
                if code or message:
                    logger.warning(f"嵌入向量返回为空，code={code}, message={message}")
                else:
                    logger.warning("嵌入向量返回为空（未知结构），建议升级 dashscope 版本或开启 debug 日志")
                return None

            vectors = np.array(embeddings, dtype="float32")
            self._embed_dim = int(vectors.shape[1])
            return vectors
        except Exception as e:
            logger.warning(f"生成嵌入向量失败: {e}")
            return None

    def _ensure_vector_index(self, table_info: Dict[str, Dict[str, Any]]) -> bool:
        if faiss is None or np is None:
            return False
        fingerprint = self._generate_schema_fingerprint(table_info)

        # 先尝试加载
        if not self._force_rebuild_vector and self._load_vector_index():
            try:
                with self._vector_meta_path.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("fingerprint") == fingerprint:
                    logger.info("向量索引加载且指纹一致，跳过重建")
                    return True
                else:
                    logger.info("检测到 schema 变更，准备重建向量索引")
            except Exception:
                logger.info("向量索引元数据损坏，准备重建")

        # 需要重建
        try:
            documents: List[str] = []
            table_names: List[str] = []
            for name, info in table_info.items():
                documents.append(self._build_document(name, info))
                table_names.append(name)

            vectors = self._embed_texts(documents)
            if vectors is None:
                logger.info("无法生成嵌入，跳过构建向量索引")
                return False

            # 保存并加载到内存
            self._save_vector_index(vectors, table_names, fingerprint)
            loaded = self._load_vector_index()
            if loaded:
                logger.info(f"向量索引构建完成，共 {len(table_names)} 条")
            return loaded
        except Exception as e:
            logger.warning(f"重建向量索引失败: {e}")
            return False

    # ---------- 文本处理 ----------
    @staticmethod
    def _tokenize_text(text_str: str) -> List[str]:
        filtered_text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", " ", text_str)
        tokens = jieba.lcut(filtered_text, cut_all=False)
        return [token.strip() for token in tokens if token.strip()]

    @staticmethod
    def _build_document(table_name: str, table_info: Dict[str, Any]) -> str:
        parts: List[str] = [table_name]
        table_comment = table_info.get("table_comment", "")
        if table_comment:
            parts.append(table_comment)
        for col_name, col_info in table_info.get("columns", {}).items():
            parts.append(col_name)
            parts.append(col_info.get("comment", ""))
        return " ".join(parts)

    # ---------- BM25 排序（返回表名序） ----------
    def _rank_tables_by_bm25(self, table_info: Dict[str, Dict[str, Any]], user_query: str, top_k: int = 10) -> List[str]:
        if not user_query or not table_info:
            return list(table_info.keys())[:top_k]
        corpus: List[str] = []
        table_names: List[str] = []
        for table_name, info in table_info.items():
            corpus.append(self._build_document(table_name, info))
            table_names.append(table_name)
        tokenized_corpus = [self._tokenize_text(doc) for doc in corpus]
        query_tokens = self._tokenize_text(user_query)
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query_tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # 直接返回 Top-K，不做阈值过滤（让 RRF 和重排来决定最终结果）
        return [table_names[i] for i in order[:top_k]]

    # ---------- 向量检索 ----------
    def _retrieve_by_vector(self, query: str, top_k: int = 10) -> List[str]:
        if faiss is None or np is None or self._faiss_index is None or not self._index_table_names:
            return []
        q_vecs = self._embed_texts([query])
        if q_vecs is None:
            return []
        # 归一化 + 余弦相似度搜索
        faiss.normalize_L2(q_vecs)
        try:
            scores, indices = self._faiss_index.search(q_vecs, top_k)  # type: ignore
            idx_list = indices[0].tolist()
            # 过滤非法索引
            names = []
            for idx in idx_list:
                if 0 <= idx < len(self._index_table_names):
                    names.append(self._index_table_names[idx])
            return names
        except Exception as e:
            logger.warning(f"FAISS 检索失败: {e}")
            return []

    # ---------- RRF 融合 ----------
    @staticmethod
    def _rrf_fusion(bm25_names: List[str], vector_names: List[str], k: int = 60) -> List[str]:
        scores: Dict[str, float] = {}
        for rank, name in enumerate(bm25_names):
            scores[name] = scores.get(name, 0.0) + 1.0 / (k + rank + 1)
        for rank, name in enumerate(vector_names):
            scores[name] = scores.get(name, 0.0) + 1.0 / (k + rank + 1)
        return [name for name, _ in sorted(scores.items(), key=lambda x: -x[1])]

    # ---------- 重排（DashScope） ----------
    def _rerank_with_dashscope(self, query: str, candidate_tables: Dict[str, Dict[str, Any]]) -> List[Tuple[str, float]]:
        if TextReRank is None:
            # 无重排依赖则按输入顺序返回等分数
            names = list(candidate_tables.keys())
            return [(n, float(len(names) - i)) for i, n in enumerate(names)]

        documents = [self._build_document(name, info) for name, info in candidate_tables.items()]
        try:
            response = TextReRank.call(
                model=self._rerank_model,
                query=query,
                documents=documents,
                top_n=len(documents),
            )
            # 解析输出：不同 SDK 版本结构不同，这里做兼容
            results: List[Tuple[str, float]] = []
            if hasattr(response, "output") and hasattr(response.output, "results"):
                # response.output.results: list with fields index, document, relevance_score
                for item in response.output.results:
                    idx = getattr(item, "index", None)
                    score = getattr(item, "relevance_score", None)
                    if idx is None:
                        # 尝试键访问
                        idx = item.get("index") if isinstance(item, dict) else None  # type: ignore
                        score = item.get("relevance_score") if isinstance(item, dict) else score  # type: ignore
                    if idx is not None and 0 <= idx < len(candidate_tables):
                        name = list(candidate_tables.keys())[idx]
                        results.append((name, float(score if score is not None else 0.0)))
            else:
                # 兜底：按原序返回
                names = list(candidate_tables.keys())
                results = [(n, float(len(names) - i)) for i, n in enumerate(names)]
            # 若模型未返回全量，补齐未出现项
            seen = {n for n, _ in results}
            for n in candidate_tables.keys():
                if n not in seen:
                    results.append((n, 0.0))
            # 最终按分数降序
            results.sort(key=lambda x: x[1], reverse=True)
            return results
        except Exception as e:
            logger.warning(f"重排序失败，回退原顺序: {e}")
            names = list(candidate_tables.keys())
            return [(n, float(len(names) - i)) for i, n in enumerate(names)]

    # ---------- 精确匹配优先（表名/注释/列名） ----------
    def _filter_relevant_tables_by_exact(self, table_info: Dict[str, Dict[str, Any]], user_query: str) -> Dict[str, Dict[str, Any]]:
        if not user_query or not table_info:
            return {}
        q_raw = user_query
        q_lower = user_query.lower()
        q_tokens = set(self._tokenize_text(user_query))

        scored: List[tuple[str, float]] = []
        for table_name, info in table_info.items():
            score = 0.0
            t_lower = table_name.lower()
            # 表名直接子串命中：最高权重
            if t_lower in q_lower or table_name in q_raw:
                score += 3.0
            # 精确词命中（切词后与表名完全相等）
            if t_lower in {t.lower() for t in q_tokens}:
                score += 2.0
            # 表注释包含查询关键词
            comment = (info.get("table_comment") or "").lower()
            if comment:
                comment_tokens = set(self._tokenize_text(comment))
                overlap = {t.lower() for t in q_tokens} & {t.lower() for t in comment_tokens}
                if overlap:
                    score += 1.5 * (len(overlap) / max(1, len(q_tokens)))
            # 列名精确命中
            for col_name in info.get("columns", {}).keys():
                if col_name.lower() in {t.lower() for t in q_tokens}:
                    score += 0.5
            if score > 0:
                scored.append((table_name, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        # 动态阈值
        if not scored:
            return {}
        max_score = scored[0][1]
        threshold = max(max_score * 0.33, 1.0)  # 精确匹配阈值更高以保证精准
        selected = [name for name, s in scored if s >= threshold][:5]
        return {name: table_info[name] for name in selected}

    # ---------- BM25 回退 ----------
    def _filter_relevant_tables_by_bm25(self, table_info: Dict[str, Dict[str, Any]], user_query: str) -> Dict[str, Dict[str, Any]]:
        if not user_query or not table_info:
            return table_info

        corpus: List[str] = []
        table_names: List[str] = []
        table_comments: List[str] = []
        for table_name, info in table_info.items():
            doc = self._build_document(table_name, info)
            corpus.append(doc)
            table_names.append(table_name)
            table_comments.append(info.get("table_comment", ""))

        tokenized_corpus = [self._tokenize_text(doc) for doc in corpus]
        query_tokens = self._tokenize_text(user_query)
        query_token_set = set(query_tokens)

        bm25 = BM25Okapi(tokenized_corpus)
        doc_scores = bm25.get_scores(query_tokens)

        enhanced_scores = doc_scores.copy()
        for i, (comment, score) in enumerate(zip(table_comments, doc_scores)):
            if score <= 0:
                continue
            comment_tokens = self._tokenize_text(comment)
            comment_token_set = set(comment_tokens)
            overlap = query_token_set & comment_token_set
            if overlap:
                overlap_ratio = len(overlap) / max(1, len(query_token_set))
                enhanced_scores[i] += score * overlap_ratio * 1.5

        scored_tables = sorted(
            [(idx, score) for idx, score in enumerate(enhanced_scores)],
            key=lambda x: x[1],
            reverse=True,
        )

        if not scored_tables:
            return {}
        max_score = scored_tables[0][1]
        threshold = max(max_score * 0.1, 0.5)
        top_indices = [i for i, s in scored_tables if s >= threshold][:5]
        filtered_table_info = {table_names[idx]: table_info[table_names[idx]] for idx in top_indices}
        logger.info(f"BM25 筛选出 {len(filtered_table_info)} 个相关表: {list(filtered_table_info.keys())}")
        return filtered_table_info

    # ---------- 对外：供 Agent 使用 ----------
    def get_table_schema(self, state: AgentState) -> AgentState:
        try:
            logger.info("开始获取数据库表 schema 信息")
            all_table_info = self._get_all_table_info()
            user_query = (state.get("user_query", "") or "").strip()

            if user_query:
                # 1) 精确匹配优先
                exact_info = self._filter_relevant_tables_by_exact(all_table_info, user_query)
                if exact_info:
                    state["db_info"] = exact_info
                else:
                    # 2) 混合检索：BM25 + 向量
                    bm25_names = self._rank_tables_by_bm25(all_table_info, user_query, top_k=10)
                    # 确保向量索引就绪（若不可用则自动跳过）
                    vector_ready = self._ensure_vector_index(all_table_info)
                    vector_names = self._retrieve_by_vector(user_query, top_k=10) if vector_ready else []

                    fused_names = self._rrf_fusion(bm25_names, vector_names, k=60) if vector_names else bm25_names

                    # 3) 重排序（可选）
                    candidates = {name: all_table_info[name] for name in fused_names}
                    reranked = self._rerank_with_dashscope(user_query, candidates)

                    # 相关性阈值过滤：只保留重排分数 >= 0.3 的表
                    RERANK_SCORE_THRESHOLD = 0.3  # 可通过环境变量 RERANK_SCORE_THRESHOLD 配置
                    threshold = float(os.getenv("RERANK_SCORE_THRESHOLD", str(RERANK_SCORE_THRESHOLD)))

                    filtered_reranked = [(n, s) for n, s in reranked if s >= threshold]

                    if filtered_reranked:
                        final_names = [n for n, _ in filtered_reranked][:5]
                        state["db_info"] = {name: all_table_info[name] for name in final_names}
                        logger.info(f"重排序后过滤（阈值>={threshold}），保留 {len(final_names)} 张表")
                    else:
                        # 若所有表都不满足阈值，说明查询与数据库不匹配
                        state["db_info"] = {}
                        logger.info(f"重排序分数均低于阈值 {threshold}，未找到相关表")
            else:
                state["db_info"] = all_table_info

            logger.info(f"获取数据库表信息成功，共 {len(state['db_info'])} 张表")
        except Exception as e:
            logger.error(f"获取数据库表信息失败: {e}", exc_info=True)
            state["db_info"] = {}
            state["execution_result"] = ExecutionResult(success=False, error="无法连接数据库或获取元数据")
        return state

if __name__ == "__main__":
    import logging
    import traceback
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    try:
        svc = DatabaseService()
        state = {"user_query": "查询所有的产品信息"}
        table_infos = svc.get_table_schema(state)
        for table_name, table_info in table_infos.items():
            print(table_info)
            print("="*80)
        
        # # 获取所有表信息
        # all_table_info = svc._get_all_table_info()
        # user_query = state["user_query"]
        
        # print("\n" + "="*80)
        # print(f"🔍 用户查询: {user_query}")
        # print("="*80 + "\n")
        
        # # 1. 精确匹配
        # exact_info = svc._filter_relevant_tables_by_exact(all_table_info, user_query)
        # if exact_info:
        #     print("✅ 精确匹配命中:")
        #     for table_name in exact_info.keys():
        #         print(f"  - {table_name}")
        #     state["db_info"] = exact_info
        # else:
        #     print("⚠️  精确匹配未命中，启动混合检索...\n")
            
        #     # 2. BM25 检索
        #     print("📊 BM25 关键词检索 (Top-10):")
        #     bm25_names = svc._rank_tables_by_bm25(all_table_info, user_query, top_k=10)
        #     print(f"DEBUG: BM25 返回 {len(bm25_names)} 个结果: {bm25_names}")
        #     for rank, name in enumerate(bm25_names, 1):
        #         comment = all_table_info[name].get("table_comment", "")
        #         print(f"  {rank:2d}. {name:30s} | {comment}")
            
        #     # 3. 向量检索
        #     vector_ready = svc._ensure_vector_index(all_table_info)
        #     vector_names = []
        #     if vector_ready:
        #         print("\n🎯 向量语义检索 (Top-10):")
        #         vector_names = svc._retrieve_by_vector(user_query, top_k=10)
        #         print(f"DEBUG: 向量检索返回 {len(vector_names)} 个结果: {vector_names}")
        #         for rank, name in enumerate(vector_names, 1):
        #             comment = all_table_info[name].get("table_comment", "")
        #             print(f"  {rank:2d}. {name:30s} | {comment}")
        #     else:
        #         print("\n⚠️  向量检索不可用（未安装或初始化失败）")
            
        #     # 4. RRF 融合
        #     print("\n🔀 RRF 融合排序:")
        #     print(f"DEBUG: 准备融合 - BM25: {len(bm25_names)} 个, Vector: {len(vector_names)} 个")
            
        #     try:
        #         fused_names = svc._rrf_fusion(bm25_names, vector_names, k=60) if vector_names else bm25_names
        #         print(f"DEBUG: 融合完成，得到 {len(fused_names)} 个结果: {fused_names}")
        #     except Exception as e:
        #         print(f"ERROR: RRF 融合失败 - {e}")
        #         traceback.print_exc()
        #         fused_names = bm25_names
            
        #     # 计算每个表的 RRF 分数
        #     rrf_scores = {}
        #     for rank, name in enumerate(bm25_names):
        #         rrf_scores[name] = rrf_scores.get(name, 0.0) + 1.0 / (60 + rank + 1)
        #     for rank, name in enumerate(vector_names):
        #         rrf_scores[name] = rrf_scores.get(name, 0.0) + 1.0 / (60 + rank + 1)
            
        #     print(f"DEBUG: RRF 分数计算完成，共 {len(rrf_scores)} 个表有分数")
            
        #     # 显示融合后的排名
        #     if fused_names:
        #         for rank, name in enumerate(fused_names[:10], 1):
        #             bm25_rank = bm25_names.index(name) + 1 if name in bm25_names else "-"
        #             vec_rank = vector_names.index(name) + 1 if name in vector_names else "-"
        #             rrf_score = rrf_scores.get(name, 0.0)
        #             comment = all_table_info.get(name, {}).get("table_comment", "")
        #             print(f"  {rank:2d}. {name:30s} | BM25: {str(bm25_rank):>3s} | Vector: {str(vec_rank):>3s} | RRF: {rrf_score:.4f} | {comment}")
        #     else:
        #         print("  ⚠️  融合结果为空")
            
        #     # 5. 重排序
        #     if fused_names:
        #         print("\n🏆 GTE-Rerank-V2 重排序:")
        #         candidates = {name: all_table_info[name] for name in fused_names[:10]}
        #         print(f"DEBUG: 准备重排序 {len(candidates)} 个候选表")
                
        #         try:
        #             reranked = svc._rerank_with_dashscope(user_query, candidates)
        #             print(f"DEBUG: 重排序完成，得到 {len(reranked)} 个结果")
                    
        #             # 阈值过滤
        #             RERANK_SCORE_THRESHOLD = float(os.getenv("RERANK_SCORE_THRESHOLD", "0.3"))
        #             filtered_reranked = [(n, s) for n, s in reranked if s >= RERANK_SCORE_THRESHOLD]
                    
        #             if not filtered_reranked:
        #                 print(f"\n⚠️  所有表的重排分数均低于阈值 {RERANK_SCORE_THRESHOLD}，未找到相关表")
        #                 print("   这说明查询内容与数据库表不匹配\n")
        #                 for name, score in reranked[:5]:
        #                     print(f"   {name:30s} | 分数: {score:.4f} (低于阈值)")
        #                 state["db_info"] = {}
        #             else:
        #                 print(f"   阈值: >={RERANK_SCORE_THRESHOLD} (低于此值的表被过滤)\n")
        #                 for rank, (name, rerank_score) in enumerate(filtered_reranked[:5], 1):
        #                     bm25_rank = bm25_names.index(name) + 1 if name in bm25_names else "-"
        #                     vec_rank = vector_names.index(name) + 1 if name in vector_names else "-"
        #                     rrf_rank = fused_names.index(name) + 1 if name in fused_names else "-"
        #                     comment = all_table_info.get(name, {}).get("table_comment", "")
        #                     print(f"  {rank}. {name:30s}")
        #                     print(f"     BM25排名: {str(bm25_rank):>3s} | 向量排名: {str(vec_rank):>3s} | RRF排名: {str(rrf_rank):>3s} | 重排分数: {rerank_score:.4f} ✓")
        #                     print(f"     注释: {comment}")
        #                     cols = list(all_table_info.get(name, {}).get('columns', {}).keys())
        #                     print(f"     字段: {', '.join(cols[:5])}{'...' if len(cols) > 5 else ''}\n")
                        
        #                 final_names = [n for n, _ in filtered_reranked[:5]]
        #                 state["db_info"] = {name: all_table_info[name] for name in final_names}
        #         except Exception as e:
        #             print(f"ERROR: 重排序失败 - {e}")
        #             traceback.print_exc()
        #             state["db_info"] = {}
        #     else:
        #         print("\n⚠️  无法进行重排序（融合结果为空）")
        #         state["db_info"] = {}
        
        # print("\n" + "="*80)
        # print(f"✨ 最终返回 {len(state['db_info'])} 张表: {list(state['db_info'].keys())}")
        # print("="*80)
        
    except Exception as e:
        print(f"\n❌ 程序异常: {e}")
        traceback.print_exc() 