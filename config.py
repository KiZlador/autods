from pathlib import Path

# LLM_MODEL = "qwen2.5-coder:7b"
LLM_MODEL = "qwen2.5-coder:14b"
LLM_BASE_URL = "http://localhost:11434"

LLM_TEMPERATURE = 0.2

PROJECT_ROOT = Path(__file__).parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINT_FILE = PROJECT_ROOT / "state" / "checkpoint.json"

ARTIFACTS_DIR.mkdir(exist_ok=True)
(PROJECT_ROOT / "state").mkdir(exist_ok=True)

MAX_AGENT_STEPS = 30