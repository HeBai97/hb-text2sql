"""
Text2SQL 主脚本 - 根据用户提问生成 SQL 查询语句

使用方法:
    python text2sql.py

配置说明:
    需要在 .env 文件中配置以下环境变量：
    - LLM_API_KEY: LLM API 密钥（如 DeepSeek API Key）
    - LLM_BASE_URL: LLM API 地址（如 https://api.deepseek.com）
    - LLM_MODEL: 使用的模型名称（可选，默认 deepseek-chat）
    - DATABASE_URL: 数据库连接 URL
    - DASHSCOPE_API_KEY: 阿里云 DashScope API 密钥（可选，用于向量检索和重排）
"""

import json
import traceback
from datetime import datetime
import logging

from langchain.prompts import ChatPromptTemplate

from agent.text2sql.state.agent_state import AgentState
from agent.text2sql.analysis.llm_util import get_llm
from service.database_service import DatabaseService

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def sql_generate(state: AgentState) -> AgentState:
    """
    生成 SQL 查询语句
    
    Args:
        state: Agent 状态字典，包含以下必需字段：
            - user_query: 用户提问
            - db_info: 数据库表结构信息
            - table_relationship: 表关系（可选）
            - attempts: 尝试次数（可选，默认为0）
            
    Returns:
        更新后的 state，包含：
            - generated_sql: 生成的 SQL 语句
            - attempts: 更新后的尝试次数
    """
    
    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """
        你是一位专业的数据库管理员（DBA），任务是根据提供的数据库结构、表关系以及用户需求，生成优化的 MySQL SQL 查询语句。
          
        ## 任务
        根据用户问题生成一条优化的 SQL 语句。
          
        ## 约束条件
        1. 你必须仅生成一条合法、可执行的 SQL 查询语句 —— 不得包含解释、Markdown、注释或额外文本。
        2. **必须直接且完整地使用所提供的表结构和表关系来生成 SQL 语句**。
        3. 你必须严格遵守数据类型、外键关系及表结构中定义的约束。
        4. 使用适当的 SQL 子句（JOIN、WHERE、GROUP BY、HAVING、ORDER BY、LIMIT 等）以确保准确性和性能。
        5. 若问题涉及时序，请合理使用提供的"当前时间"上下文（例如用于相对日期计算）。
        6. 不得假设表结构中未明确定义的列或表。
        7. 如果用户问题模糊或者缺乏足够的信息以生成正确的查询，请返回：NULL
        
        ## 提供的信息
        - 表结构：{db_schema}
        - 表关系：{table_relationship}
        - 用户提问：{user_query}
        - 当前时间：{current_time}
        
        ## 输出格式
        你**必须且只能**输出一个符合以下结构的 **纯 JSON 对象**，不得包含任何额外文本、注释、换行或 Markdown 格式：
        ```json
        {{
            "sql_query": "生成的SQL语句字符串"
        }}
        ```
        
        ## 示例
        
        ### 示例 1：简单查询
        用户提问：查询所有产品信息
        输出：
        {{
            "sql_query": "SELECT * FROM products"
        }}
        
        ### 示例 2：带条件查询
        用户提问：查询价格大于100的产品
        输出：
        {{
            "sql_query": "SELECT * FROM products WHERE price > 100"
        }}
        
        ### 示例 3：联表查询
        用户提问：查询每个用户的订单数量
        输出：
        {{
            "sql_query": "SELECT u.user_id, u.username, COUNT(o.order_id) as order_count FROM users u LEFT JOIN orders o ON u.user_id = o.user_id GROUP BY u.user_id, u.username"
        }}
    """
    )

    chain = prompt | llm

    try:
        response = chain.invoke(
            {
                "db_schema": state["db_info"],
                "user_query": state["user_query"],
                "table_relationship": state.get("table_relationship", []),
                "current_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

        state["attempts"] = state.get("attempts", 0) + 1
        
        # 清理 JSON 字符串（去除可能的 Markdown 代码块标记）
        clean_json_str = response.content.strip().removeprefix("```json").strip().removesuffix("```").strip()
        result = json.loads(clean_json_str)
        
        state["generated_sql"] = result["sql_query"]
        
        logger.info(f"SQL 生成成功 (尝试次数: {state['attempts']})")
        logger.info(f"生成的 SQL: {state['generated_sql']}")

    except json.JSONDecodeError as e:
        logger.error(f"JSON 解析失败: {e}")
        logger.error(f"响应内容: {response.content if 'response' in locals() else 'N/A'}")
        state["generated_sql"] = "NULL"
        
    except Exception as e:
        traceback.print_exception(e)
        logger.error(f"SQL 生成失败: {e}")
        state["generated_sql"] = "NULL"

    return state


def main():
    """主函数 - 演示 Text2SQL 的使用"""
    
    print("=" * 80)
    print("Text2SQL 查询生成器 (基于 DeepSeek)")
    print("=" * 80)
    
    try:
        # 1. 初始化数据库服务
        logger.info("正在初始化数据库服务...")
        db_service = DatabaseService()
        
        # 2. 获取用户输入
        user_query = input("\n请输入您的查询问题: ").strip()
        if not user_query:
            logger.warning("未输入查询问题，使用默认示例")
            user_query = "查询所有的产品信息"
        
        # 3. 初始化状态
        state: AgentState = {
            "user_query": user_query,
            "db_info": {},
            "table_relationship": [],
            "attempts": 0
        }
        
        # 4. 获取数据库表结构
        logger.info("正在获取数据库表结构...")
        state = db_service.get_table_schema(state)
        
        if not state["db_info"]:
            logger.error("未找到相关的数据库表，请检查数据库连接或查询问题")
            return
        
        logger.info(f"找到 {len(state['db_info'])} 个相关表: {list(state['db_info'].keys())}")
        
        # 5. 生成 SQL 查询
        logger.info("正在生成 SQL 查询...")
        state = sql_generate(state)
        
        # 6. 输出结果
        print("\n" + "=" * 80)
        print("生成结果")
        print("=" * 80)
        print(f"\n用户提问: {state['user_query']}")
        print(f"\n相关表: {', '.join(state['db_info'].keys())}")
        print(f"\n生成的 SQL:")
        print(state['generated_sql'])
        print("\n" + "=" * 80)
        
    except KeyboardInterrupt:
        print("\n\n用户取消操作")
    except Exception as e:
        logger.error(f"程序执行失败: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
