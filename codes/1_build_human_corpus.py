"""
Sample the human texts of the corpus, in English and in French

For each language, the script draws 167 news articles in each of six themes,
all written before ChatGPT, and cuts each one at a paragraph or sentence break
to its first 150-300 words.

    en  BBC News 2017-2021, from the Hugging Face dataset
        RealTimeData/bbc_news_alltime (one config per month). The theme comes
        from the section in the article URL.
    fr  Le Monde 2012-2018, from the Hugging Face dataset mteb/mlsum, config
        "fr" (the train split of MLSUM, Scialom et al. 2020). The theme comes
        from the field `topic`. The period starts in 2012 because the Santé and
        Sciences sections start then.

Writes data/texts/human/<text_id>.txt (the normalised text, one paragraph) and
data/metadata/human.csv (text_id, language, theme, title, description,
published_date, link, n_words), and appends the date of the download to
data/README.md.

The cleaning rules (trim, looks_clean and the MLSUM_* patterns) are in the
HUMAN TEXTS section of functions.py.
"""

import logging
from datetime import date
from importlib import import_module

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from functions import (
    MLSUM_CREDIT,
    MLSUM_CROSSHEAD,
    MLSUM_LEFTOVER_CREDIT,
    MLSUM_LINK,
    looks_clean,
    normalise,
    trim,
    word_count,
)

config = import_module("0_config")

logging.basicConfig(
    format="{asctime} {levelname} {name}: {message}",
    style="{",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("1_build_human_corpus")

# PARAMETERS ---------------------------------------------------------------------------------------

N_PER_THEME = 167  # 6 themes x 167 = 1,002 human texts per language.
METADATA_COLUMNS = [
    "text_id",
    "language",
    "theme",
    "title",
    "description",
    "published_date",
    "link",
    "n_words",
]

# 1. BBC NEWS --------------------------------------------------------------------------------------

BBC = "RealTimeData/bbc_news_alltime"
BBC_MONTHS = [f"{year}-{month:02d}" for year in range(2017, 2022) for month in range(1, 13)]
BBC_COLUMNS = ["title", "description", "published_date", "link", "content"]
BBC_STALE_ID_GAP = 1_000_000
# Theme of an article, from the section of its URL
BBC_THEMES = {
    "economy": r"/news/business-",
    "politics": r"/news/(?:uk-)?politics-",
    "health": r"/news/health-",
    "science": r"/news/science-environment-",
    "culture": r"/news/entertainment-arts-",
    "sport": r"/sport/",
}

# Convert the months to pandas
bbc_months = [
    load_dataset(BBC, month, split="train").to_pandas().loc[:, BBC_COLUMNS] for month in BBC_MONTHS
]
bbc = pd.concat(bbc_months, ignore_index=True).drop_duplicates("link").drop_duplicates("title")

# The dataset dates some articles by the month in which they were collected, not by the month in
# which they were published: "Hawking: Black holes store information" is dated April 2019 but
# appeared in August 2015. The prompt of 2_generate_ai_texts.py gives the publication date, so a
# wrong date makes the generator write about later events. The number that ends a BBC URL grows
# by about 350,000 a month, and an article whose number lies more than BBC_STALE_ID_GAP (about
# three months) below the median number of its month is dropped as older than its date.
bbc_id = bbc["link"].str.extract(r"(\d+)$")[0].astype(float)
month_median_id = bbc_id.groupby(bbc["published_date"].str[:7]).transform("median")
is_stale = bbc_id < month_median_id - BBC_STALE_ID_GAP
logger.info("en: %d articles dropped as older than their date", is_stale.sum())
bbc = bbc.loc[~is_stale]

# Identify the topic
is_live = bbc["link"].str.contains("/live/")
bbc["theme"] = pd.Series(None, index=bbc.index, dtype=object)
for theme, pattern in BBC_THEMES.items():
    bbc["theme"] = bbc["theme"].mask(bbc["link"].str.contains(pattern) & ~is_live, theme)

bbc = bbc.assign(
    title=pd.col("title").str.replace(r" - BBC (News|Sport)$", "", regex=True),
    language="en",
).dropna(subset=["theme"])

# 2. LE MONDE (MLSUM) ------------------------------------------------------------------------------

MLSUM = "mteb/mlsum"
MLSUM_FILES = [f"fr/train-0000{i}-of-00003.parquet" for i in range(3)]
MLSUM_YEARS = range(2012, 2019)
MLSUM_THEMES = {
    "economie": "economy",
    "politique": "politics",
    "sante": "health",
    "sciences": "science",
    "planete": "science",
    "culture": "culture",
    "sport": "sport",
}
MLSUM_COLUMNS = ["title", "description", "published_date", "link", "content", "theme", "language"]

mlsum_paths = [hf_hub_download(MLSUM, file, repo_type="dataset") for file in MLSUM_FILES]
mlsum = (
    pd.concat([pd.read_parquet(path) for path in mlsum_paths], ignore_index=True)
    .loc[
        # The dates are written dd/mm/yyyy.
        pd.col("date").str[-4:].astype(int).isin(MLSUM_YEARS) & pd.col("topic").isin(MLSUM_THEMES)
    ]
    .drop_duplicates("url")
    .drop_duplicates("title")
    .assign(
        theme=pd.col("topic").map(MLSUM_THEMES),
        # The photo caption and its credit are cut at the start, and the article is cut at the
        # first link to another article.
        content=pd.col("text")
        .str.replace(MLSUM_CREDIT, "", n=1, regex=True)
        .str.replace(MLSUM_LINK, "", n=1, regex=True),
        description=pd.col("summary"),
        published_date=pd.col("date")
        .pipe(pd.to_datetime, format="%d/%m/%Y")
        .dt.strftime("%Y-%m-%d"),
        link=pd.col("url"),
        language="fr",
    )
    # An article that still opens with a caption credit is discarded.
    .loc[~pd.col("content").str.contains(MLSUM_LEFTOVER_CREDIT)]
    .loc[:, MLSUM_COLUMNS]
)

# 3. TRIM, CLEAN AND SAMPLE ------------------------------------------------------------------------

samples = []
for language, articles in [("en", bbc), ("fr", mlsum)]:
    # Every article is cut to its first MIN_WORDS-MAX_WORDS words (0_config.py), and an article
    # that still shows a scraping residue is discarded.
    usable = (
        articles.assign(
            trimmed=pd.col("content").map(
                lambda text: trim(text, config.MIN_WORDS, config.MAX_WORDS)
            )
        )
        .dropna(subset=["trimmed"])
        .loc[pd.col("trimmed").map(looks_clean)]
    )
    # A Le Monde crosshead glued to the next sentence is a residue of the French texts only.
    if language == "fr":
        usable = usable.loc[~usable["trimmed"].str.contains(MLSUM_CROSSHEAD)]
    logger.info(
        "%s: usable articles per theme\n%s", language, usable["theme"].value_counts().to_string()
    )

    # N_PER_THEME articles are drawn per theme, then numbered within each theme by date and URL,
    # which gives ids such as fr_economy_042.
    sample = (
        usable.groupby("theme", group_keys=False)
        .sample(n=N_PER_THEME, random_state=config.SEED)
        .sort_values(["theme", "published_date", "link"])
        .reset_index(drop=True)
    )
    number = sample.groupby("theme").cumcount().add(1).astype(str).str.zfill(3)
    samples.append(sample.assign(text_id=language + "_" + sample["theme"] + "_" + number))

corpus = pd.concat(samples, ignore_index=True).assign(
    text=pd.col("trimmed").map(normalise),
    n_words=pd.col("text").map(word_count),
)

# 4. WRITE THE TEXTS, THE METADATA AND THE DOWNLOAD LOG --------------------------------------------

out_dir = config.TEXTS / config.HUMAN_SOURCE
out_dir.mkdir(parents=True, exist_ok=True)
for text_id, text in zip(corpus["text_id"], corpus["text"], strict=True):
    (out_dir / f"{text_id}.txt").write_text(text + "\n", encoding="utf-8")

config.METADATA.mkdir(parents=True, exist_ok=True)
corpus.loc[:, METADATA_COLUMNS].to_csv(config.METADATA / "human.csv", index=False)

with (config.DATA / "README.md").open("a", encoding="utf-8") as readme:
    readme.write(
        f"- {date.today().isoformat()}: human corpus built from {BBC} "
        f"({BBC_MONTHS[0]} to {BBC_MONTHS[-1]}) and {MLSUM} fr train "
        f"({MLSUM_YEARS[0]}-{MLSUM_YEARS[-1]}), {len(corpus)} texts, seed {config.SEED}.\n"
    )

logger.info("%d human texts written to %s", len(corpus), out_dir)
