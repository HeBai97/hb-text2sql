from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# 统一的 Agent 状态字典类型
AgentState = Dict[str, Any]


@dataclass
class ExecutionResult:
    success: bool
    rows: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None

