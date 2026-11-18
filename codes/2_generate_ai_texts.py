"""
Generate the AI counterpart of every human text, for one generator

For each human text, the generator receives the title, the section, the publication date and
the length of the human text (prompts in 0_config.py) and writes the opening of an article of its
own, EXTRA_WORDS words longer than the human text. The answer is then cut at the sentence break
closest to the length of the human text, as the human text was cut from its article. The text is
kept only when the generator finished on its own and the cut text falls within the range of the
human texts and close to the length of its human counterpart.

Reads data/metadata/human.csv (written by 1_build_human_corpus.py) and writes
    data/texts/<model>/<text_id>.txt         the normalised and cut text
    data/metadata/generations/<model>.jsonl  one line per call: prompt, raw output, tokens,
                                             finish reason, duration, status, timestamp

The script resumes where it stopped: a text whose .txt file already exists is skipped. A failed
call is logged, tried again in the next passes of the same run (--passes), then at the next run.

Usage, from the repository root:
    uv run python codes/2_generate_ai_texts.py --list-models sspcloud
    uv run python codes/2_generate_ai_texts.py --model gemma4-26b --language fr --limit 5
    uv run python codes/2_generate_ai_texts.py --model gemma4-26b --workers 8
    uv run python codes/2_generate_ai_texts.py --model gemma4-31b --workers 20
    uv run python codes/2_generate_ai_texts.py --model claude-haiku-5.5 --extra-words 400
"""

import argparse
import json
import logging
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from importlib import import_module

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from functions import (
    call_generator,
    cut_to_length,
    list_models,
    looks_like_refusal,
    normalise,
    word_count,
)

config = import_module("0_config")

logging.basicConfig(
    format="{asctime} {levelname} {name}: {message}",
    style="{",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
# The HTTP library of the OpenAI SDK logs every request at INFO, which would bury the progress of a
# run of thousands of calls. Its logger is "httpx" or "httpx2", depending on the version.
for http_logger in ("httpx", "httpx2"):
    logging.getLogger(http_logger).setLevel(logging.WARNING)
logger = logging.getLogger("2_generate_ai_texts")

load_dotenv(config.ROOT / ".env")

# PARAMETERS ---------------------------------------------------------------------------------------

# A text is saved only when the generator finished on its own ("stop" for the OpenAI-compatible
# APIs and the Gemini client, "end_turn" for Anthropic), when it can be cut within the length range
# of the human texts (config.MIN_WORDS to config.MAX_WORDS), and when the cut text is within
# LENGTH_TOLERANCE of the length of its human counterpart, so that length never reveals the label.
# A text cut by the token limit, refused (looks_like_refusal), empty, too short or impossible to
# cut is logged but not saved, and tried again later.
ACCEPTED_FINISH_REASONS = ("stop", "end_turn")
LENGTH_TOLERANCE = 0.15
# Words asked beyond the length of the human text, so that the cut falls before the closing
# sentences that a generator writes even when it is asked for an opening (see cut_to_length).
# --extra-words raises it for the texts that a generator keeps writing too short: on 18 November
# 2026, Claude Haiku 5.5 wrote about 60% of the length asked for 17 long texts, five passes in a
# row, and these 17 texts were asked 400 extra words instead. The value is logged with each call.
EXTRA_WORDS = 150
# Seconds to wait before a new pass over the failed texts, so that a busy server can recover.
PAUSE_BETWEEN_PASSES_S = 300
# Failed or rejected calls in a row after which the run stops: a wrong key, a server that is down,
# or a generator that always runs out of tokens.
MAX_CONSECUTIVE_FAILURES = 50

# 1. COMMAND-LINE ARGUMENTS ------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument(
    "--model", choices=sorted(config.MODELS), help="generator key from MODELS in 0_config.py"
)
parser.add_argument(
    "--limit", type=int, default=None, help="only N missing texts, drawn at random (test run)"
)
parser.add_argument(
    "--language", choices=["en", "fr"], default=None, help="only the texts of one language"
)
parser.add_argument(
    "--extra-words",
    type=int,
    default=EXTRA_WORDS,
    help=f"words asked beyond the length of the human text (default {EXTRA_WORDS})",
)
parser.add_argument("--workers", type=int, default=2, help="parallel requests (default 2)")
parser.add_argument(
    "--passes", type=int, default=5, help="passes over the texts that failed (default 5)"
)
parser.add_argument(
    "--list-models",
    metavar="PROVIDER",
    help="print the model ids served by an OpenAI-compatible provider and exit",
)
args = parser.parse_args()

if args.list_models:
    # The list is the output the command was asked for, hence print rather than logging.
    print("\n".join(list_models(args.list_models)))
    sys.exit()
if args.model is None:
    parser.error("--model is required")

# 2. HUMAN TEXTS AND PROMPTS -----------------------------------------------------------------------

human = pd.read_csv(
    config.METADATA / "human.csv",
    usecols=["text_id", "language", "theme", "title", "published_date", "n_words"],
    dtype={"text_id": "str"},
    parse_dates=["published_date"],
)
if args.language is not None:
    human = human.loc[human["language"] == args.language]

# The prompt is written in the language of the human text. It gives the publication date of the
# human text, written out ("3 January 2017", "1er janvier 2017"), and a target length equal to
# the length of the human text rounded to 10 words, plus EXTRA_WORDS (or --extra-words).
human["date"] = [
    f"{'1er' if (language, date.day) == ('fr', 1) else date.day} "
    f"{config.MONTHS[language][date.month - 1]} {date.year}"
    for language, date in zip(human["language"], human["published_date"], strict=True)
]
human["prompt"] = [
    config.USER_PROMPT[language].format(
        n_words=int(round(n_words, -1)) + args.extra_words,
        section=config.SECTIONS[language][theme],
        date=date,
        title=title,
    )
    for language, theme, date, title, n_words in zip(
        human["language"],
        human["theme"],
        human["date"],
        human["title"],
        human["n_words"],
        strict=True,
    )
]
texts = human.to_dict("records")

out_dir = config.TEXTS / args.model
out_dir.mkdir(parents=True, exist_ok=True)
missing = [text for text in texts if not (out_dir / f"{text['text_id']}.txt").exists()]
logger.info("%s: %d of %d texts already there", args.model, len(texts) - len(missing), len(texts))
# A test run draws its texts at random, with the project seed, so that it covers every theme.
todo = (
    missing
    if args.limit is None
    else random.Random(config.SEED).sample(missing, min(args.limit, len(missing)))
)

# Each generator has its own log, because a single file for about 16,000 calls would approach
# GitHub's 100 MB limit.
log_path = config.METADATA / "generations" / f"{args.model}.jsonl"
log_path.parent.mkdir(parents=True, exist_ok=True)

# 3. GENERATION ------------------------------------------------------------------------------------

# The worker threads only wait for the API (call_generator). Each answer is normalised, saved and
# logged by the main thread as soon as it arrives, so that no two threads ever write to the same
# file. Free APIs fail transiently (the Gemini API answers HTTP 500 or 503 to many calls at busy
# hours), so the texts that failed are sent again in later passes, after a pause, until none fails
# or --passes is reached.
#
# A run of errors that never ends means that the key is wrong or that the server is down: the run
# stops after MAX_CONSECUTIVE_ERRORS failed calls in a row, and the same command resumes it later.
# When the main thread stops for any reason (that one, Ctrl+C, a full disk), the calls still queued
# are cancelled, so that no request is sent whose answer would be thrown away.
for number in range(1, args.passes + 1):
    if number > 1:
        logger.info("pause of %d seconds before pass %d", PAUSE_BETWEEN_PASSES_S, number)
        time.sleep(PAUSE_BETWEEN_PASSES_S)
    logger.info("pass %d: %d to generate", number, len(todo))
    counts = {"ok": 0, "rejected": 0, "error": 0}
    consecutive_failures = 0
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        log_path.open("a", encoding="utf-8") as log,
    ):
        futures = {
            pool.submit(call_generator, args.model, text["language"], text["prompt"]): text
            for text in todo
        }
        try:
            for future in tqdm(as_completed(futures), total=len(futures)):
                text = futures[future]
                record = {
                    "text_id": text["text_id"],
                    "language": text["language"],
                    "source": args.model,
                    "model_id": config.MODELS[args.model]["model"],
                    "provider": config.MODELS[args.model]["provider"],
                    "prompt_version": config.PROMPT_VERSION,
                    "system_prompt": config.SYSTEM_PROMPT[text["language"]],
                    "prompt": text["prompt"],
                    "extra_words": args.extra_words,
                    "max_output_tokens": config.MAX_OUTPUT_TOKENS,
                    "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                try:
                    result = future.result()
                except Exception as error:
                    # One failed call must not stop a run of thousands: it is logged and tried
                    # again in the next pass.
                    logger.warning("%s: call failed for %s: %r", args.model, text["text_id"], error)
                    record.update(status="error", error=repr(error))
                else:
                    normalised = normalise(result["raw_text"], title=text["title"])
                    full_n_words = word_count(normalised)
                    cut = cut_to_length(
                        normalised, text["n_words"], config.MIN_WORDS, config.MAX_WORDS
                    )
                    n_words = 0 if cut is None else word_count(cut)
                    refusal = looks_like_refusal(normalised)
                    accepted = (
                        result["finish_reason"] in ACCEPTED_FINISH_REASONS
                        and not refusal
                        and abs(n_words - text["n_words"]) <= LENGTH_TOLERANCE * text["n_words"]
                    )
                    if accepted:
                        # The text is written to a temporary file and then renamed, so that a run
                        # killed during the write never leaves a truncated .txt that the next run
                        # would take for a finished text.
                        path = out_dir / f"{text['text_id']}.txt"
                        temporary = path.with_suffix(".tmp")
                        temporary.write_text(cut + "\n", encoding="utf-8")
                        temporary.replace(path)
                    record.update(
                        result,
                        full_n_words=full_n_words,
                        text_n_words=n_words,
                        refusal=refusal,
                        status="ok" if accepted else "rejected",
                    )
                counts[record["status"]] += 1
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                # The line is flushed at once, so that the log stays complete if the run is killed.
                log.flush()
                consecutive_failures = 0 if record["status"] == "ok" else consecutive_failures + 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(f"{consecutive_failures} failed or rejected calls in a row")
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    logger.info("pass %d: %s", number, counts)

    todo = [text for text in todo if not (out_dir / f"{text['text_id']}.txt").exists()]
    if not todo:
        break

if todo:
    logger.warning("%d texts still missing: run the same command again later", len(todo))
    sys.exit(1)
