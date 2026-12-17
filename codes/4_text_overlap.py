"""
Measure how much of its human article each AI text repeats.

For every AI text, the script counts the longest run of consecutive words that the text shares
with its human counterpart (same text_id), with longest_shared_run (functions.py). A long run is
a sign that the generator recalled the published article rather than wrote a new one. The notebook
uses the result to test whether such recalled texts explain why GPT-6 Luna is hard to detect when
it is left out of the training sample.

Writes
    data/features/overlap.parquet  one row per AI text: text_id, source, language and longest_run,
                                   the number of words in the longest shared run

Usage, from the repository root:
    uv run python codes/4_text_overlap.py
"""

import logging
from importlib import import_module

from functions import load_corpus, longest_shared_run

config = import_module("0_config")

logging.basicConfig(
    format="{asctime} {levelname} {name}: {message}",
    style="{",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("4_text_overlap")

# A run of this many words or more is reported as a recalled passage in the log
MIN_RUN = 12

# 1. CORPUS ----------------------------------------------------------------------------------------

corpus = load_corpus()
human = corpus.loc[corpus["source"] == config.HUMAN_SOURCE, ["text_id", "text"]]
ai = corpus.loc[corpus["source"] != config.HUMAN_SOURCE].merge(
    human, on="text_id", how="left", suffixes=("", "_human"), validate="many_to_one"
)
logger.info("%d AI texts of %d generators", len(ai), ai["source"].nunique())

# 2. LONGEST SHARED RUN ----------------------------------------------------------------------------

overlap = ai.assign(
    longest_run=[
        longest_shared_run(text, text_human)
        for text, text_human in zip(ai["text"], ai["text_human"], strict=True)
    ]
).loc[:, ["text_id", "source", "language", "longest_run"]]

config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
overlap_path = config.FEATURES_DIR / "overlap.parquet"
overlap.to_parquet(overlap_path, index=False)
logger.info("%d rows written to %s", len(overlap), overlap_path)
logger.info(
    "AI texts that share at least %d consecutive words with their human counterpart:\n%s",
    MIN_RUN,
    overlap.assign(recalled=overlap["longest_run"] >= MIN_RUN)
    .groupby("source")["recalled"]
    .agg(["sum", "mean"])
    .to_string(),
)
