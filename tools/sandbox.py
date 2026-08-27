"""Песочница для безопасного выполнения Python-кода агентом."""
import ast
import io
import sys
import traceback
import os
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import duckdb

from state.manager import StateManager

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# разрешенные библиотеки
ALLOWED_ROOTS = {
    "pandas", "numpy", "sklearn", "scipy", "matplotlib", 
    "seaborn", "imblearn", "math", "statistics", "random", 
    "json", "re", "datetime", "io", "typing", "os", "pathlib", "duckdb", "tabulate"
}

# все что агент создаст сохранится между вызовами
PERSISTENT_ENV = {
    "pd": pd, "np": np, "plt": plt, "sns": sns, "os": os, "Path": Path, "duckdb": duckdb,
    "train_test_split": train_test_split,
    "RandomForestClassifier": RandomForestClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "LogisticRegression": LogisticRegression,
    "KMeans": KMeans,
    "StandardScaler": StandardScaler,
    "accuracy_score": accuracy_score,
    "classification_report": classification_report,
    "confusion_matrix": confusion_matrix,
    "roc_curve": roc_curve, 
    "auc": auc,
    "SMOTE": SMOTE,
}

def check_imports(code: str) -> tuple[bool, str]:
    """проверяет, что в коде используются только разрешенные импорты."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Синтаксическая ошибка в коде: {e}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split('.')[0]
                if root not in ALLOWED_ROOTS:
                    return False, f"Запрещенный импорт: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split('.')[0]
                if root not in ALLOWED_ROOTS:
                    return False, f"Запрещенный импорт: {node.module}"
    return True, "OK"


def execute_python(code: str, state: StateManager) -> str:
    """выполняет Python-код"""
    is_safe, msg = check_imports(code)
    if not is_safe:
        return f"Ошибка безопасности: {msg}"

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    captured_out = io.StringIO()
    captured_err = io.StringIO()
    sys.stdout = captured_out
    sys.stderr = captured_err

    try:
        PERSISTENT_ENV["df"] = state.df.copy() if state.df is not None else None
        
        exec_locals = {}
        exec(code, PERSISTENT_ENV, exec_locals)
        
        PERSISTENT_ENV.update(exec_locals)
        
        if "df" in exec_locals and isinstance(exec_locals["df"], pd.DataFrame):
            state.df = exec_locals["df"]
            state.operations.append(code)
            
        out = captured_out.getvalue()
        err = captured_err.getvalue()
        
        out = out.encode('utf-8', errors='replace').decode('utf-8')
        err = err.encode('utf-8', errors='replace').decode('utf-8')
        
        result = ""
        if out:
            result += f"--- STDOUT ---\n{out.strip()}\n"
        if err:
            result += f"--- STDERR ---\n{err.strip()}\n"
        if not out and not err:
            result = "ОШИБКА: Код выполнен, но вывод пуст. ТЫ ЗАБЫЛ ФУНКЦИЮ print(). Добавь print() к тем переменным или метрикам, которые нужно показать пользователю."
            
        return result

    except Exception as e:
        tb = traceback.format_exc()
        tb = tb.encode('utf-8', errors='replace').decode('utf-8')
        return f"--- ИСКЛЮЧЕНИЕ ---\n{type(e).__name__}: {e}\n{tb}"
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr