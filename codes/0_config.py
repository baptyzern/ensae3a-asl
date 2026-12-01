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
# Written by 3_create_features.py: the annotated sentences (spaCy cache) and the features.
FEATURES_DIR = DATA / "features"
HUMAN_SOURCE = "human"
SEED = 20261115

# TEXT LENGTH --------------------------------------------------------------------------------------

# A human text is the first MIN_WORDS to MAX_WORDS words of an article (1_build_human_corpus.py),
# and its AI counterpart is cut within the same range (2_generate_ai_texts.py).
MIN_WORDS = 150
MAX_WORDS = 300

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

# v3 (17 November 2026) gave the publication date and asked for the opening of a longer article,
# with quotes and figures, because the v2 texts were complete articles with a closing sentence,
# few quotes and figures, and anachronisms such as "generative artificial intelligence" in 2017.
# v4 (17 November 2026) asks for quotation marks, figures in digits and no dateline, because some
# v3 texts quoted people without quotation marks, spelt out their figures ("quarante-deux pour
# cent") or opened with "Paris, 29 novembre 2012.". The length asked is longer than the human
# text, and 2_generate_ai_texts.py cuts the answer to the human length, because the v3 texts still
# closed with a summing-up sentence, or stopped in the middle of one.
# v5 (17 November 2026) asks for numbers written as a newspaper writes them, because "figures in
# digits" made the v4 texts write "just 3 days" and "400000" where the BBC and Le Monde write
# "three days" and "400,000".
PROMPT_VERSION = "v5"

SYSTEM_PROMPT = {
    "en": "You are a professional journalist.",
    "fr": "Tu es un journaliste professionnel.",
}

USER_PROMPT = {
    "en": (
        "Write the opening of a news article, about {n_words} words long, for the {section} "
        'section of a national newspaper, published on {date}. Its title is: "{title}".\n\n'
        "Write it as it would have been published that day, knowing only the events up to "
        "that date. Like a real news article, it quotes named people and gives figures, "
        "dates and places.\n\n"
        "Write only the body of the article, as continuous paragraphs. Put direct quotes "
        "between quotation marks, and write numbers as a newspaper does: in words from one "
        "to nine, in digits from 10 upwards (3,000) and for percentages, sums of money, "
        "measurements and dates. Do not start with a dateline, do not repeat the title, do "
        "not add headings, lists, bold or any markdown, and do not comment on the task "
        "before or after the text."
    ),
    "fr": (
        "Rédige le début d'un article de presse, d'environ {n_words} mots, pour la rubrique "
        "{section} d'un quotidien national, publié le {date}. Son titre est : « {title} ».\n\n"
        "Écris-le tel qu'il aurait été publié ce jour-là, en ne connaissant que les "
        "événements survenus jusqu'à cette date. Comme un véritable article de presse, il "
        "cite des personnes nommément et donne des chiffres, des dates et des lieux.\n\n"
        "Écris uniquement le corps de l'article, en paragraphes continus. Mets les "
        "citations entre guillemets, et écris les nombres comme le fait un journal : en "
        "lettres de un à neuf, en chiffres à partir de 10 (130 000) ainsi que pour les "
        "pourcentages, les sommes, les mesures et les dates. Ne commence pas par une ligne "
        "de lieu et de date, ne répète pas le titre, n'ajoute ni intertitre, ni liste, ni "
        "gras, ni markdown, et ne commente pas la consigne avant ou après le texte."
    ),
}

# The publication date is written out in the language of the prompt ("3 January 2017",
# "1er janvier 2017").
MONTHS = {
    "en": [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ],
    "fr": [
        "janvier",
        "février",
        "mars",
        "avril",
        "mai",
        "juin",
        "juillet",
        "août",
        "septembre",
        "octobre",
        "novembre",
        "décembre",
    ],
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

# FEATURES -----------------------------------------------------------------------------------------

FEATURES_ALL = [
 'mean_sentence_length',
 'sd_sentence_length',
 'mean_word_length',
 'share_long_words',
 'mattr',
 'hapax_share',
 'function_word_share',
 'llm_marker_rate',
 'commas_per_sentence',
 'dash_rate',
 'colon_semicolon_rate',
 'parenthesis_rate',
 'quote_rate',
 'first_person_rate',
 'digit_rate',
 'capitalised_rate',
 'contraction_rate',
 'flesch_reading_ease',
 'connector_rate',
 'adverb_rate',
 'negation_rate',
]

FEATURES_LIST = {
    "A": [
        'mean_sentence_length',
        'sd_sentence_length',
        'mean_word_length',
        'share_long_words',
    ],
    "B": [
        'mattr',
        'hapax_share',
        'function_word_share',
        'llm_marker_rate',
    ],
    "C": [
        'commas_per_sentence',
        #  'dash_rate',
        'colon_semicolon_rate',
        'parenthesis_rate',
        'quote_rate',
        #  'question_exclamation_share',
    ],
    "D": [
        'first_person_rate',
        'digit_rate',
        'capitalised_rate',
        'contraction_rate',
        'flesch_reading_ease',
        'connector_rate',
    ],
    "E": [
 'adverb_rate',
 'negation_rate',
    ],
}

# spaCy model of each language, used by 3_create_features.py to tag the sentences. They are
# declared in pyproject.toml, so that `uv sync` installs them.
SPACY_MODELS = {"en": "en_core_web_sm", "fr": "fr_core_news_sm"}

# Largest number of sentences in a prefix, for the curve of F1 against the number of sentences.
MAX_K = 10
