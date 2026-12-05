"""Print the local demo tokens from .env, so you know which one to paste where.

Run it in your own terminal only (never on the projected screen):
    python scripts/show_demo_tokens.py
"""
import json
from pathlib import Path

from dotenv import dotenv_values

values = dotenv_values(Path(__file__).resolve().parents[1] / ".env")

for variable, page in [
    ("MV_COORDINATOR_TOKENS", "Investigations page (plan a visit, record what was found)"),
    ("MV_EXPERT_TOKENS", "Expert portal AND expert verification on the Investigations page"),
]:
    raw = values.get(variable) or "{}"
    tokens = json.loads(raw)
    if not tokens:
        print(f"{variable}: empty. Add one in .env, then restart the API.")
        continue
    for name, token in tokens.items():
        print(f"{variable} ({name}) -> use on: {page}")
        print(f"    {token}\n")
