# 🤖 Auto Data Scientist (`dsagent`)

A local, terminal-based AI agent powered by Qwen (via Ollama) that acts as an autonomous Data Scientist. It performs Exploratory Data Analysis (EDA), feature engineering, model training, and visualization through a **secure, stateful Python sandbox**.

Built with a ReAct (Reasoning and Acting) architecture, it translates natural language requests into executable, safe Python code, maintaining full context and version control of your data throughout the session.

---

## ✨ Key Features

- **🔒 Secure Code Execution**: A custom Python sandbox with AST-based import validation. Only whitelisted libraries (`pandas`, `sklearn`, `matplotlib`, `duckdb`, etc.) are allowed to run.
- **🧠 Stateful Memory**: Persistent execution environment. Variables (like trained `model` or `X_train`) are preserved between tool calls, enabling multi-step ML pipelines.
- **⏪ Version Control & Rollback**: Track every data transformation. Use `/rollback N` to undo operations, or save/load named checkpoints (`/save experiment_1`, `/load experiment_1`) to switch between hypotheses seamlessly.
- **📊 Full Data Science Stack**: Native support for EDA, missing value handling, SMOTE for balancing, `scikit-learn` model training, and `matplotlib`/`seaborn` visualization.
- **🚀 Rich CLI Experience**: Beautiful terminal output with Markdown tables (`tabulate`), loading spinners, graceful `Ctrl+C` interruption, and an `/undo` command to clean up chat context.
- **🌐 Large Dataset Support**: Built-in support for `duckdb` to query massive CSV files without exhausting RAM, and direct URL loading via `pandas`.

---

## 📂 Project Structure

```text
auto_ds/
├── agent/                  # Core agent logic (ReAct loop, LLM wrapper, prompts)
├── state/                  # State management (DataFrame history, named checkpoints)
├── tools/                  # Secure sandbox execution and tool registry
├── artifacts/              # Generated plots, models, and parquet data snapshots
├── main.py                 # CLI entry point
├── config.py               # Configuration settings (model name, paths)
├── pyproject.toml          # Project metadata and dependencies
└── README.md               # This file
```

---

## ⚙️ Installation

### 1. Prerequisites
Ensure you have [Ollama](https://ollama.com/) installed and running on your machine. Pull a capable coding model (14B is recommended for reliable tool-calling and reasoning):
```bash
ollama pull qwen2.5-coder:14b
```
*(Note: `qwen2.5-coder:7b` also works but may require more explicit prompting).*

### 2. Setup the Project
Clone the repository and set up a virtual environment:
```bash
git clone https://github.com/YOUR_USERNAME/auto-data-scientist.git
cd auto-data-scientist
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
Install the project in editable mode (this also registers the `dsagent` CLI command):
```bash
pip install -e .
```

---

## 🚀 Usage

Start the agent by simply typing:
```bash
dsagent
```

### Example Workflow

**1. Load and Explore Data**
```text
Вы: Load the public dataset: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
Name the columns: 'preg', 'plas', 'pres', 'skin', 'test', 'mass', 'pedi', 'age', 'class'.
Show the first 3 rows as a markdown table.
```

**2. Train a Model**
```text
Вы: Split the data into train/test (80/20, random_state=42). 
Train a LogisticRegression model to predict 'class' and print the accuracy and classification report.
```

**3. Visualize and Save**
```text
Вы: Plot the ROC curve, save it as 'roc.png' in the 'artifacts' folder, and print the AUC score.
```

### Useful CLI Commands
| Command | Description |
| :--- | :--- |
| `/save [name]` | Save current data state and history to a named checkpoint. |
| `/load [name]` | Restore a previously saved checkpoint. |
| `/list` | Show all available saved checkpoints. |
| `/rollback N` | Undo the last `N` data operations (e.g., `/rollback 1`). |
| `/undo` | Remove the last user prompt and agent response from the AI's context. |
| `/status` | Display current DataFrame shape, target column, and operation history length. |
| `/reset` | Clear the entire chat history. |

---

## 🛠️ Under the Hood

- **LLM Orchestration**: Custom ReAct loop with robust JSON fallback parsing to handle local model quirks.
- **Anti-Infinite-Loop Protection**: Detects repeated identical code executions and halts gracefully with a helpful error message.
- **Persistent Environment**: Uses a shared `exec_globals` dictionary in the sandbox, allowing the agent to reference variables created in previous steps (e.g., `model.predict(X_test)` works because `model` and `X_test` are retained).