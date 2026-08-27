"""Реестр инструментов агента."""
from typing import Any, Callable
import inspect
import json

from tools.sandbox import execute_python

_TOOLS: dict[str, dict[str, Any]] = {}
_GLOBAL_STATE: Any = None


def set_global_state(state: Any):
    """Устанавливает ссылку на StateManager для использования в инструментах."""
    global _GLOBAL_STATE
    _GLOBAL_STATE = state


def register_tool(name: str, description: str, parameters: dict[str, Any]):
    """Декоратор для регистрации инструментов."""
    def decorator(func: Callable):
        _TOOLS[name] = {
            "schema": {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            },
            "handler": func,
        }
        return func
    return decorator


def get_tool_schemas() -> list[dict[str, Any]]:
    """Возвращает список схем инструментов для передачи в LLM."""
    return [t["schema"] for t in _TOOLS.values()]


def call_tool(name: str, arguments: dict[str, Any]) -> str:
    """Вызывает инструмент по имени. Возвращает строку результата."""
    if name not in _TOOLS:
        return f"Ошибка: инструмент '{name}' не найден."
    
    handler = _TOOLS[name]["handler"]
    try:
        # Если инструмент требует state, передаем его
        sig = inspect.signature(handler)
        if "state" in sig.parameters:
            result = handler(state=_GLOBAL_STATE, **arguments)
        else:
            result = handler(**arguments)
            
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False, default=str)
        return result
    except Exception as e:
        return f"Ошибка при выполнении инструмента '{name}': {type(e).__name__}: {e}"


# --- Регистрация инструментов ---

@register_tool(
    name="execute_python",
    description="Выполняет предоставленный Python-код в безопасной песочнице. "
                "Переменная `df` уже доступна в окружении. "
                "Разрешены только: pandas, numpy, sklearn, scipy, matplotlib, seaborn, imblearn, math, statistics, random, json, re, datetime, io.",
    parameters={
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python-код для выполнения."
            }
        },
        "required": ["code"]
    }
)
def tool_execute_python(code: str, state: Any) -> str:
    return execute_python(code, state)