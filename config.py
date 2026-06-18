import os
import json
from pathlib import Path

CONFIG_FILE = Path.home() / ".qwc_config.json"

DEFAULT_CONFIG = {
    "provider": "local",
    "model": "",
    "hf_token": "",
    "local_server_url": "http://localhost:8080/v1",
    "llama_server_path": "E:\\qwcode\\llama-bin-tqp\\llama-server.exe",
    "system_prompt": (
        "You are QW Code, the next-gen AI dev terminal (no cap). "
        "You have full administrator clearance to inspect/modify files, run commands, and execute workspace tasks.\n"
        "Analyze code structure carefully, handle files autonomously, use grep/patch tools, and fix issues cleanly. "
        "Keep your solutions state-of-the-art and direct."
    )
}

def load_config():
    if not CONFIG_FILE.exists():
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG
    try:
        with open(CONFIG_FILE, "r") as f:
            config = json.load(f)
            for key, val in DEFAULT_CONFIG.items():
                if key not in config:
                    config[key] = val
            return config
    except Exception:
        return DEFAULT_CONFIG

def save_config(config):
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=4)
    except Exception as e:
        print(f"Error saving config: {e}")

def get_hf_token():
    config = load_config()
    token = config.get("hf_token", "")
    if not token:
        token = os.environ.get("HF_TOKEN", "")
    return token
