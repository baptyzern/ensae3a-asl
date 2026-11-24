"""
Compute the stylometric features of every text and of its first k sentences

The script chains the functions of functions.py, in three steps:
    1. load_corpus reads the texts, normalises their typography and drops EXCLUDED_TEXT_IDS;
       sentence_table splits them into sentences (split_sentences);
    2. annotate tags each sentence with spaCy and counts its words, commas, adverbs... The
       annotation takes several minutes, so it is cached in sentences.parquet and only the
       sentences missing from the cache (a new generator, a changed text) are tagged again;
    3. compute_features sums the counts over the first k sentences, k = 1, ..., MAX_K, and over
       the whole text, and turns them into rates.

Writes
    data/features/sentences.parquet  one row per sentence: its counts and its lemmas
    data/features/features.parquet   one row per view of a text (first k sentences, or the whole
                                     text): the features of FEATURES (functions.py)
A test run (--limit) writes sentences_limit<N>.parquet and features_limit<N>.parquet instead, so
that it never overwrites the files of the full corpus.

The spaCy models are installed by `uv sync` (they are declared in pyproject.toml).

Usage, from the repository root:
    uv run python codes/3_create_features.py --limit 20    # test run, 20 text_ids at random
    uv run python codes/3_create_features.py
    uv run python codes/3_create_features.py --reannotate  # tag every sentence again
"""

import argparse
import logging
import random
from importlib import import_module

import pandas as pd

from functions import FEATURES, annotate, compute_features, load_corpus, sentence_table

config = import_module("0_config")

logging.basicConfig(
    format="{asctime} {levelname} {name}: {message}",
    style="{",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("3_create_features")

# The columns that identify a sentence: a cached sentence is reused only when its text is the same.
SENTENCE_KEYS = ["source", "text_id", "position", "text"]

# 1. COMMAND-LINE ARGUMENTS ------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument(
    "--limit",
    type=int,
    default=None,
    help="only N text_ids drawn at random, each with all its sources (test run)",
)
parser.add_argument(
    "--max-k",
    type=int,
    default=config.MAX_K,
    help=f"largest number of sentences in a prefix (default {config.MAX_K})",
)
parser.add_argument(
    "--reannotate", action="store_true", help="tag every sentence again, ignoring the cache"
)
args = parser.parse_args()

# 2. CORPUS AND SENTENCES --------------------------------------------------------------------------

corpus = load_corpus()
if args.limit is not None:
    # A test run draws text_ids, not texts, so that each human text keeps its AI counterparts.
    text_ids = sorted(corpus["text_id"].unique())
    drawn = random.Random(config.SEED).sample(text_ids, min(args.limit, len(text_ids)))
    corpus = corpus.loc[corpus["text_id"].isin(drawn)].reset_index(drop=True)
logger.info(
    "%d texts of %d sources (%d text_ids)",
    len(corpus),
    corpus["source"].nunique(),
    corpus["text_id"].nunique(),
)

sentences = sentence_table(corpus)
logger.info("%d sentences", len(sentences))

suffix = "" if args.limit is None else f"_limit{args.limit}"
config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
sentences_path = config.FEATURES_DIR / f"sentences{suffix}.parquet"
features_path = config.FEATURES_DIR / f"features{suffix}.parquet"

# 3. ANNOTATION ------------------------------------------------------------------------------------

if sentences_path.exists() and not args.reannotate:
    cached = pd.read_parquet(sentences_path)
    # The cached sentences that are still in the corpus, and the sentences that are not cached yet.
    kept = cached.merge(sentences[SENTENCE_KEYS], on=SENTENCE_KEYS, how="inner")
    todo = (
        sentences.merge(cached[SENTENCE_KEYS], on=SENTENCE_KEYS, how="left", indicator=True)
        .loc[pd.col("_merge") == "left_only"]
        .drop(columns="_merge")
        .reset_index(drop=True)
    )
    logger.info("%d sentences read from %s, %d to tag", len(kept), sentences_path, len(todo))
    annotated = pd.concat([kept, annotate(todo)], ignore_index=True) if len(todo) else kept
else:
    logger.info("tagging %d sentences with spaCy", len(sentences))
    annotated = annotate(sentences)

annotated = annotated.sort_values(["source", "text_id", "position"]).reset_index(drop=True)
# Lemmas read back from Parquet are arrays and new ones are lists: they are all written as lists.
annotated["lemmas"] = annotated["lemmas"].map(list)
annotated.to_parquet(sentences_path, index=False)
logger.info("annotated sentences written to %s", sentences_path)

# 4. FEATURES --------------------------------------------------------------------------------------

features = compute_features(annotated, max_k=args.max_k)

# Every text must have exactly one row for the whole text, and no feature should be missing: a
# missing value means a view without any word, which the classifiers could not use.
n_full = features["full"].sum()
if n_full != len(corpus):
    raise RuntimeError(f"{n_full} rows for the whole texts, but {len(corpus)} texts")
missing = features[list(FEATURES)].isna().sum()
if missing.any():
    logger.warning("missing values:\n%s", missing.loc[missing > 0].to_string())

features.to_parquet(features_path, index=False)
logger.info("%d views of %d texts written to %s", len(features), n_full, features_path)
views = [str(k) for k in range(1, args.max_k + 1)] + ["full"]
logger.info(
    "views per source and k:\n%s",
    features.assign(view=features["k"].astype(str).where(~features["full"], "full"))
    .pivot_table(index="source", columns="view", values="text_id", aggfunc="size", fill_value=0)
    .reindex(columns=views, fill_value=0)
    .to_string(),
)
