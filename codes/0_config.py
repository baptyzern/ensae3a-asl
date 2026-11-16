"""
Settings for the project

The scripts and codes/functions.py load it with import_module("0_config")

Every script runs from the repository root, for example:
    uv run python codes/2_generate_ai_texts.py --model gemma4-26b --limit 5
"""

from pathlib import Path
from typing import Any

# PATHS --------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TEXTS = DATA / "texts"
METADATA = DATA / "metadata"
OUTPUT = ROOT / "output"
FIGURES = OUTPUT / "figures"
TABLES = OUTPUT / "tables"
HUMAN_SOURCE = "human"
SEED = 20261115

# MODELS -------------------------------------------------------------------------------------------

MODELS: dict[str, dict[str, Any]] = {
    # Three free models of SSP Cloud
    "gemma4-26b": {
        "provider": "sspcloud",
        "model": "gemma4-26b-moe",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
    },
    "qwen3.6-35b": {"provider": "sspcloud", "model": "qwen3-6-35b-moe"},
    "qwen3.8-27b": {"provider": "sspcloud", "model": "qwen3-8-27b"},
    # Free model of the Gemini API
    "gemma4-31b": {"provider": "gemini", "model": "gemma-4-31b-it"},
    # Two free models of the server
    "ministral3-14b": {"provider": "pse", "model": "Ministral-3-14B-Reasoning-2512-Q4_K_M"},
    "llama3.1-8b": {"provider": "pse", "model": "Meta-Llama-3.1-8B-Instruct-Q4_K_M"},
    # Two paid models
    "gpt-6-luna": {"provider": "openai", "model": "gpt-6-luna"},
    "claude-haiku-5.5": {"provider": "anthropic", "model": "claude-haiku-5-5"},
}

# Each OpenAI-compatible provider has a base URL, given directly or through an environment
# variable, and an environment variable that holds its key. The keys are read from .env (see
# .env.example) and never written in the code.
OPENAI_COMPATIBLE: dict[str, dict[str, str | None]] = {
    "sspcloud": {"base_url": "https://llm.lab.sspcloud.fr/api", "key_env": "SSPCLOUD_API_KEY"},
    "pse": {"base_url_env": "PSE_BASE_URL", "key_env": "PSE_API_KEY"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY"},
}

# PROMPTS ------------------------------------------------------------------------------------------

PROMPT_VERSION = "v2"

SYSTEM_PROMPT = {
    "en": "You are a professional journalist.",
    "fr": "Tu es un journaliste professionnel.",
}

USER_PROMPT = {
    "en": (
        "Write a news article of about {n_words} words for the {section} section of a "
        'national newspaper. Its title is: "{title}".\n\n'
        "Write only the body of the article, in plain prose. Do not repeat the title, "
        "do not add headings, lists, bold or any markdown, and do not comment on the "
        "task before or after the text."
    ),
    "fr": (
        "Rédige un article de presse d'environ {n_words} mots pour la rubrique {section} "
        "d'un quotidien national. Son titre est : « {title} ».\n\n"
        "Écris uniquement le corps de l'article, en prose continue. Ne répète pas le "
        "titre, n'ajoute ni intertitre, ni liste, ni gras, ni markdown, et ne commente "
        "pas la consigne avant ou après le texte."
    ),
}

SECTIONS = {
    "en": {
        "economy": "Business",
        "politics": "Politics",
        "health": "Health",
        "science": "Science and Environment",
        "culture": "Culture",
        "sport": "Sport",
    },
    "fr": {
        "economy": "Économie",
        "politics": "Politique",
        "health": "Santé",
        "science": "Sciences et Planète",
        "culture": "Culture",
        "sport": "Sport",
    },
}

MAX_OUTPUT_TOKENS = 16384
