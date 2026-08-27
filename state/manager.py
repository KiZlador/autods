"""Менеджер состояния: хранит DataFrame и историю операций."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config import PROJECT_ROOT, ARTIFACTS_DIR


@dataclass
class StateManager:
    """
    Хранит текущий DataFrame и историю операций (в виде строк кода).
    При откате - проигрывает операции заново.
    Поддерживает именованные чекпоинты.
    """
    df: pd.DataFrame | None = None
    operations: list[str] = field(default_factory=list)
    target_column: str | None = None
    task_type: str | None = None  # 'classification' | 'regression' | None
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)  # выводы о данных

    def load_csv(self, path: str | Path) -> str:
        path = Path(path)
        if not path.exists():
            return f"Файл не найден: {path}"
        self.df = pd.read_csv(path)
        self.operations = [f"df = pd.read_csv('{path}')"]
        return f"Загружен файл {path}. Форма: {self.df.shape}"

    def apply_operation(self, code: str) -> str:
        if self.df is None:
            return "Ошибка: данные не загружены."
        local_ctx = {"df": self.df.copy(), "pd": pd}
        try:
            exec(code, {}, local_ctx)
        except Exception as e:
            return f"Ошибка выполнения кода: {type(e).__name__}: {e}"
        if "df" not in local_ctx:
            return "Ошибка: код не вернул переменную df."
        self.df = local_ctx["df"]
        self.operations.append(code)
        return f"Операция применена. Новая форма: {self.df.shape}"

    def rollback(self, steps: int = 1) -> str:
        if steps <= 0 or steps > len(self.operations):
            return f"Нельзя откатиться на {steps} шагов. Всего операций: {len(self.operations)}"
        ops_to_replay = self.operations[:len(self.operations) - steps]
        if not ops_to_replay:
            return "Нечего откатывать."
        local_ctx = {"pd": pd}
        try:
            for op in ops_to_replay:
                exec(op, {}, local_ctx)
        except Exception as e:
            return f"Ошибка при откате: {type(e).__name__}: {e}"
        self.df = local_ctx.get("df")
        self.operations = ops_to_replay
        return f"Откат на {steps} шагов. Текущая форма: {self.df.shape if self.df is not None else 'N/A'}"

    def to_checkpoint(self, name: str = "default") -> str:
        """Сохраняет мета-состояние в JSON с указанным именем."""
        state_dir = PROJECT_ROOT / "state"
        state_dir.mkdir(exist_ok=True)
        
        path = state_dir / f"checkpoint_{name}.json"
        checkpoint = {
            "name": name,
            "target_column": self.target_column,
            "task_type": self.task_type,
            "operations": self.operations,
            "metrics": self.metrics,
            "notes": self.notes,
        }
        if self.df is not None:
            snapshot_path = ARTIFACTS_DIR / f"data_{name}.parquet"
            self.df.to_parquet(snapshot_path)
            checkpoint["data_snapshot"] = str(snapshot_path)
            
        path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2))
        return f"Чекпоинт '{name}' сохранен: {path}"

    def from_checkpoint(self, name: str = "default") -> str:
        """Загружает состояние из чекпоинта с указанным именем."""
        path = PROJECT_ROOT / "state" / f"checkpoint_{name}.json"
        if not path.exists():
            return f"Чекпоинт '{name}' не найден."
            
        checkpoint = json.loads(path.read_text())
        self.target_column = checkpoint.get("target_column")
        self.task_type = checkpoint.get("task_type")
        self.operations = checkpoint.get("operations", [])
        self.metrics = checkpoint.get("metrics", {})
        self.notes = checkpoint.get("notes", [])
        
        snapshot = checkpoint.get("data_snapshot")
        if snapshot and Path(snapshot).exists():
            self.df = pd.read_parquet(snapshot)
            return f"Чекпоинт '{name}' загружен. Форма данных: {self.df.shape}"
            
        if self.operations:
            local_ctx = {"pd": pd}
            try:
                for op in self.operations:
                    exec(op, {}, local_ctx)
                self.df = local_ctx.get("df")
                return f"Чекпоинт '{name}' загружен (операции проиграны). Форма: {self.df.shape if self.df is not None else 'N/A'}"
            except Exception as e:
                return f"Ошибка при проигрывании операций чекпоинта '{name}': {e}"
        return f"Чекпоинт '{name}' загружен, но данных нет."

    def list_checkpoints(self) -> str:
        """Возвращает список доступных чекпоинтов."""
        state_dir = PROJECT_ROOT / "state"
        if not state_dir.exists():
            return "Нет сохраненных чекпоинтов."
        
        checkpoints = [f.stem.replace("checkpoint_", "") for f in state_dir.glob("checkpoint_*.json")]
        if not checkpoints:
            return "Нет сохраненных чекпоинтов."
            
        return "Доступные чекпоинты:\n" + "\n".join(f"  - {cp}" for cp in sorted(checkpoints))