"""Агент"""
from __future__ import annotations
import json
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.status import Status

from agent.llm import LocalLLM
from agent.prompts import SYSTEM_PROMPT
from tools.registry import get_tool_schemas, call_tool
from config import MAX_AGENT_STEPS

console = Console()


class Agent:
    def __init__(self):
        self.llm = LocalLLM()
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        self.tools = get_tool_schemas()
        self.last_tool_code = ""
        self.repeated_calls = 0

    def _add_user_message(self, text: str):
        self.messages.append({"role": "user", "content": text})

    def _add_assistant_message(self, message: dict[str, Any]):
        msg_to_save = {"role": "assistant", "content": message.get("content", "")}
        if "tool_calls" in message and message["tool_calls"]:
            msg_to_save["tool_calls"] = message["tool_calls"]
        self.messages.append(msg_to_save)

    def _add_tool_message(self, name: str, content: str):
        self.messages.append({"role": "tool", "name": name, "content": content})

    def _extract_tool_calls(self, response: dict[str, Any]) -> list[dict[str, Any]] | None:
        if response.get("tool_calls"):
            return response["tool_calls"]
        
        content = response.get("content", "").strip()
        if not content:
            return None

        clean_content = content
        if clean_content.startswith("```json"): clean_content = clean_content[7:]
        elif clean_content.startswith("```"): clean_content = clean_content[3:]
        if clean_content.endswith("```"): clean_content = clean_content[:-3]
        clean_content = clean_content.strip()

        try:
            parsed = json.loads(clean_content)
            if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
                return [{"function": parsed}]
        except json.JSONDecodeError:
            pass

        start = content.find('{')
        end = content.rfind('}')
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(content[start:end+1])
                if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
                    return [{"function": parsed}]
            except json.JSONDecodeError:
                pass
        return None

    def run(self, user_input: str):
        self._add_user_message(user_input)

        with console.status("[bold green]Агент анализирует и выполняет код...[/bold green]", spinner="dots"):
            for step in range(MAX_AGENT_STEPS):
                try:
                    response = self.llm.chat(self.messages, tools=self.tools)
                except KeyboardInterrupt:
                    console.print("\n[yellow]⚠ Генерация прервана пользователем.[/yellow]")
                    if self.messages and self.messages[-1]["role"] == "user":
                        self.messages.pop()
                    return

                self._add_assistant_message(response)
                tool_calls = self._extract_tool_calls(response)
                
                if tool_calls:
                    for tc in tool_calls:
                        fn = tc.get("function", {})
                        name = fn.get("name")
                        args_raw = fn.get("arguments", {})
                        
                        args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                        current_code = args.get("code", "")

                        if current_code.strip() == self.last_tool_code.strip():
                            self.repeated_calls += 1
                        else:
                            self.repeated_calls = 0
                            self.last_tool_code = current_code

                        if self.repeated_calls >= 2:
                            console.print("\n[red]⚠ Обнаружен цикл: агент пытается выполнить один и тот же код.[/red]")
                            if len(self.messages) >= 2:
                                self.messages.pop()
                                self.messages.pop()
                            return

                        console.print(f"[dim]  > вызов инструмента: {name}[/dim]")
                        result = call_tool(name, args)
                        result = result.encode('utf-8', errors='replace').decode('utf-8')
                        
                        if len(result) > 8000:
                            result = result[:8000] + "\n[...обрезано...]"
                        console.print(f"[dim]  < результат получен ({len(result)} символов)[/dim]")
                        self._add_tool_message(name, result)
                    continue

                content = response.get("content", "").strip()
                if content:
                    if '"name": "execute_python"' in content:
                        forced_calls = self._extract_tool_calls({"content": content})
                        if forced_calls:
                            for tc in forced_calls:
                                fn = tc.get("function", {})
                                name = fn.get("name")
                                args_raw = fn.get("arguments", {})
                                args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                                
                                console.print(f"[dim]  > вызов инструмента: {name} (исправлено)[/dim]")
                                result = call_tool(name, args)
                                result = result.encode('utf-8', errors='replace').decode('utf-8')
                                console.print(f"[dim]  < результат получен ({len(result)} символов)[/dim]")
                                self._add_tool_message(name, result)
                            continue

                    console.print(Panel(Markdown(content), title="Агент", border_style="green"))
                return

        console.print("[red]Достигнут лимит шагов агента. Прерываю.[/red]")

    def undo_last(self) -> bool:
        """Удаляет последний запрос пользователя и ответ агента из контекста."""
        if len(self.messages) >= 2:
            if self.messages[-1]["role"] == "assistant" and self.messages[-2]["role"] == "user":
                self.messages.pop()  # Удаляем ответ агента
                self.messages.pop()  # Удаляем запрос пользователя
                console.print("[bold green]✅[/bold green] [dim]Последний запрос и ответ удалены из памяти агента.[/dim]")
                return True
            elif self.messages[-1]["role"] == "user":
                self.messages.pop()
                console.print("[bold green]✅[/bold green] [dim]Последний запрос удален из памяти агента.[/dim]")
                return True
        
        console.print("[yellow]⚠ Нечего отменять (история пуста).[/yellow]")
        return False

    def reset(self):
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.last_tool_code = ""
        self.repeated_calls = 0