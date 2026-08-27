"""Точка входа. Консольный интерфейс."""
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from agent.core import Agent
from state.manager import StateManager
from tools.registry import set_global_state

console = Console()

BANNER = """
[bold cyan]Auto Data Scientist[/bold cyan]
Локальный ИИ-ассистент для работы с данными.

Команды:
  /reset          - сбросить историю чата
  /clear          - очистить экран
  /quit           - выйти
  /save [имя]     - сохранить чекпоинт (по умолчанию 'default')
  /load [имя]     - загрузить чекпоинт (по умолчанию 'default')
  /list           - показать список сохраненных чекпоинтов
  /status         - показать текущее состояние данных
  /undo           - удалить последний запрос и ответ из контекста
  /rollback N     - откатить последние N операций с данными (например, /rollback 1)
"""


def main():
    console.print(BANNER)
    
    state = StateManager()
    set_global_state(state)
    agent = Agent()

    while True:
        try:
            user_input = Prompt.ask("\n[bold yellow]Вы[/bold yellow]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Выход.[/dim]")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split()
            cmd = parts[0].lower().strip()
            
            if cmd == "/quit":
                console.print("[dim]Выход.[/dim]")
                break
            elif cmd == "/reset":
                agent.reset()
                console.print("[dim]История чата полностью сброшена.[/dim]")
                continue
            elif cmd == "/clear":
                console.clear()
                continue
            elif cmd == "/undo":
                agent.undo_last()
                continue
            elif cmd == "/status":
                if state.df is None:
                    console.print("[yellow]Данные не загружены.[/yellow]")
                else:
                    console.print(f"[cyan]Форма:[/cyan] {state.df.shape}")
                    console.print(f"[cyan]Целевая колонка:[/cyan] {state.target_column or 'не задана'}")
                    console.print(f"[cyan]Тип задачи:[/cyan] {state.task_type or 'не определен'}")
                    console.print(f"[cyan]Операций в истории:[/cyan] {len(state.operations)}")
                continue
            elif cmd == "/save":
                name = parts[1] if len(parts) > 1 else "default"
                console.print(state.to_checkpoint(name))
                continue
            elif cmd == "/load":
                name = parts[1] if len(parts) > 1 else "default"
                console.print(state.from_checkpoint(name))
                continue
            elif cmd == "/list" or cmd == "/checkpoints":
                console.print(state.list_checkpoints())
                continue
            elif cmd.startswith("/rollback"):
                steps = int(parts[1]) if len(parts) > 1 else 1
                console.print(state.rollback(steps))
                continue
            else:
                console.print(f"[red]Неизвестная команда: {cmd}. Используйте / для команд.[/red]")
                continue

        try:
            agent.run(user_input)
        except Exception as e:
            console.print(Panel(f"[red]Ошибка:[/red] {type(e).__name__}: {e}", border_style="red"))


if __name__ == "__main__":
    main()