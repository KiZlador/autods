"""Обертка над локальной Qwen через Ollama с поддержкой tool calling."""
from typing import Any
import ollama

from config import LLM_MODEL, LLM_BASE_URL, LLM_TEMPERATURE


def clean_surrogates(text: Any) -> str:
    """Жестко удаляет любые некорректные Unicode-суррогаты из строки."""
    if text is None:
        return ""
    if not isinstance(text, str):
        return str(text)
    return text.encode('utf-8', errors='replace').decode('utf-8')


class LocalLLM:
    def __init__(self, model: str = LLM_MODEL):
        self.model = model
        self.client = ollama.Client(host=LLM_BASE_URL)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Один вызов LLM с гарантированной очисткой и поддержкой разных версий ollama."""
        
        # 1. Очищаем входящие сообщения перед отправкой
        clean_messages = []
        for msg in messages:
            clean_msg = {"role": msg.get("role", "")}
            if "content" in msg:
                clean_msg["content"] = clean_surrogates(msg["content"])
            if "tool_calls" in msg:
                clean_msg["tool_calls"] = msg["tool_calls"]
            clean_messages.append(clean_msg)

        # 2. Делаем запрос
        response = self.client.chat(
            model=self.model,
            messages=clean_messages,
            tools=tools or [],
            options={"temperature": LLM_TEMPERATURE},
        )
        
        # 3. Безопасно извлекаем ответ
        clean_message = {"role": "assistant", "content": ""}
        
        if hasattr(response, 'message'):
            msg_obj = response.message
            clean_message["content"] = clean_surrogates(getattr(msg_obj, 'content', ''))
            
            if hasattr(msg_obj, 'tool_calls') and msg_obj.tool_calls:
                # Преобразуем объекты tool_calls в словари
                clean_message["tool_calls"] = [
                    tc.model_dump() if hasattr(tc, 'model_dump') else dict(tc) 
                    for tc in msg_obj.tool_calls
                ]
                
        else:
            raw_message = response.get("message", {})
            if isinstance(raw_message, dict):
                clean_message["content"] = clean_surrogates(raw_message.get("content", ""))
                if "tool_calls" in raw_message:
                    clean_message["tool_calls"] = raw_message["tool_calls"]

        return clean_message