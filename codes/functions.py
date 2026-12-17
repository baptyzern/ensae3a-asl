"""
Hold the functions shared by the numbered scripts and the notebook.

The module has eight sections:
    TEXT NORMALISATION  normalise, word_count and normalise_typography, applied identically to
                        human and AI texts
    SENTENCES           split_sentences, the sentence table and the sentence-prefix views
    HUMAN TEXTS         trim and looks_clean, the cleaning rules of the BBC and Le Monde articles
    CORPUS              load_corpus, which reads data/texts/ into one DataFrame
    OVERLAP             longest_shared_run, the longest run of words an AI text shares with its
                        human counterpart
    GENERATORS          call_generator and the clients of the OpenAI-compatible APIs, Gemini and
                        Anthropic
    ANNOTATION          get_nlp and annotate, which tag every sentence with spaCy
    FEATURES            the stylometric features: counts per sentence, summed over the first k
                        sentences, then turned into rates

It is imported by 1_build_human_corpus.py, 2_generate_ai_texts.py, 3_create_features.py,
4_text_overlap.py and the notebook, with `from functions import ...` once codes/ is on the import
path.
"""

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import pandas as pd

# A module name cannot start with a digit in an import statement, so the numbered configuration
# file is loaded with import_module.
config = import_module("0_config")

# TEXT NORMALISATION -------------------------------------------------------------------------------
#
# The classifier must learn who wrote a text, not how each source formats it. Every text is
# therefore reduced to one paragraph of plain prose before it is written to data/texts/: the
# reasoning trace, a heading that repeats the title, the markdown and the preamble are removed, and
# all whitespace becomes single spaces. The raw generator output is kept in
# data/metadata/generations/<model>.jsonl.
#
# The generators are allowed to reason before writing. Most APIs return the reasoning in a separate
# field that is never read into the text: vLLM on SSP Cloud and llama.cpp on the PSE server use
# `reasoning_content`, Anthropic uses `thinking` blocks, and the Gemini API flags its reasoning
# parts with `thought: true`. Some servers, however, put the reasoning inside the content itself
# (`<think>...</think>`), and strip_reasoning removes it.

# A reasoning block written inside the content: a <think>, <thought> or <thinking> tag closed by
# the same tag, the [THINK]...[/THINK] block of the Mistral reasoning models (Ministral 3 on the PSE
# server, should llama.cpp fail to parse it), or an Open WebUI <details> block.
_REASONING = re.compile(
    r"<(think|thought|thinking)>.*?</\1>|\[THINK\].*?\[/THINK\]"
    r"|<details type=\"reasoning\".*?</details>",
    flags=re.DOTALL | re.IGNORECASE,
)
# A first line that only introduces the text ("Sure, here is the article:").
_PREAMBLE = re.compile(
    r"^(sure|certainly|here is|here's|of course|voici|bien sûr)[^\n]*\n+",
    flags=re.IGNORECASE,
)
# Bold and underline markers, heading hashes and list bullets.
_MARKDOWN = re.compile(r"(\*\*|__|^#+\s*|^\s*[-*]\s+)", flags=re.MULTILINE)
_NON_WORD = re.compile(r"[\W_]+")
_WHITESPACE = re.compile(r"\s+")


def _comparable(line: str) -> str:
    """Return a line in lower case, with markdown and punctuation reduced to single spaces."""
    return _NON_WORD.sub(" ", line).strip().lower()


def strip_reasoning(text: str) -> str:
    """Remove the reasoning blocks that a server returned inside the content."""
    return _REASONING.sub("", text)


def strip_title(text: str, title: str) -> str:
    """Remove a heading that repeats the title.

    Most generators write the title as a heading although the prompt asks them
    not to. Only the first non-empty line is examined, and it is dropped when it
    equals the title once case, markdown and punctuation are ignored.
    """
    lines = text.strip().split("\n")
    if lines and _comparable(lines[0]) == _comparable(title):
        lines = lines[1:]
    return "\n".join(lines)


def normalise(text: str, title: str | None = None) -> str:
    """Return the text as one paragraph of plain prose.

    The preamble is removed before the title, because a generator that writes
    both puts the preamble first. Paragraph breaks are collapsed last, so that
    the line-based rules for headings and bullets still see the lines.
    """
    text = strip_reasoning(text)
    text = _PREAMBLE.sub("", text.strip())
    if title is not None:
        text = strip_title(text, title)
    text = _MARKDOWN.sub("", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


# A generator that declines the task says so in its first words ("I can't write this one", "Je ne
# peux pas rédiger cet article"), or opens with a note saying that it made the people fictional.
# On 18 November 2026, Claude Haiku 5.5 answered so to about 3% of the prompts, mostly about deaths,
# illnesses or accusations involving real people, and some of these answers were as long as a
# human text. A news article never opens with a first-person sentence outside quotation marks, so
# the rule only looks at the very start of the text.
_REFUSAL = re.compile(
    r"^(?:\*?note\b|I (?:can't|cannot|won't|will not|should say)\b|I'm (?:not able|unable)\b"
    r"|Je ne (?:peux|vais) pas (?:rédiger|écrire|produire)\b)",
    flags=re.IGNORECASE,
)


def looks_like_refusal(text: str) -> bool:
    """Return True when a normalised answer declines the task instead of writing the article."""
    return bool(_REFUSAL.match(text))


def word_count(text: str) -> int:
    """Return the number of whitespace-separated words in the text."""
    return len(text.split())


# The sources write the same signs differently, and the difference would let a classifier tell
# the source from its typography rather than from its style. On 24 November 2026, among about
# 1,000 texts per source and language: gpt-6-luna wrote curly quotes (“ ”) in 976 of its English
# texts and curly apostrophes (’) in all its French ones, while Claude Haiku 5.5 never did and the
# BBC almost never did; Le Monde, as MLSUM gives it, mixes « » (472 texts) and " (383); and the
# BBC writes its asides with a hyphen between spaces (" - ", 576 English texts), which no
# generator does. normalise_typography therefore writes every quote as ", every apostrophe as '
# and every aside dash as an en dash. The number of asides is kept, since it is a genuine trait of
# style (577 human English texts have one, against 1 for Claude Haiku 5.5); only the sign changes.
#
# A few Le Monde texts start inside a quotation whose opening mark was lost ('Sustainia" aura-t-il
# le même succès'). They are left as they are: a rule that restores the mark either missed the
# texts that also end inside a quotation or added a mark to three Qwen texts. The English human
# texts also have an odd number of quotes more often (23%, against 1 to 6% for the generators),
# because a quotation that runs over several paragraphs is not closed at the end of each one. No
# feature may therefore rely on quotes coming in pairs.

# Opening and closing quotes, with the inner space of French typography (« mot » -> "mot").
_QUOTE_OPEN = re.compile(r"[«“„]\s?")
_QUOTE_CLOSE = re.compile(r"\s?[»”]")
# Curly apostrophes and single quotes.
_APOSTROPHE = re.compile(r"[’‘]")
# An em dash is always an aside, glued or not ("in 2014—signals"). Before a punctuation mark, the
# space after it is dropped ("Dallas —, un à Tokyo" -> "Dallas –, un à Tokyo").
_EM_DASH_BEFORE_PUNCTUATION = re.compile(r"\s*—(?=[,.;:!?)])")
_EM_DASH = re.compile(r"\s*—\s*")
# A hyphen or an en dash after a space, and before a space or a punctuation mark ("veut-il croire
# -, dépassé"). A glued hyphen ("well-known", "-5") or en dash (a range, "2017–2021") is left
# alone.
_SPACED_DASH = re.compile(r"(?<=\s)[-–](?=\s|[,.;:!?)])")
# The rules apply in this order: the em dash before a punctuation mark comes before any em dash.
_TYPOGRAPHY_RULES = [
    (_QUOTE_OPEN, '"'),
    (_QUOTE_CLOSE, '"'),
    (_APOSTROPHE, "'"),
    (_EM_DASH_BEFORE_PUNCTUATION, " –"),
    (_EM_DASH, " – "),
    (_SPACED_DASH, "–"),
]


def normalise_typography(text: str) -> str:
    """Write every text with the same quotes, apostrophes and aside dashes."""
    for pattern, replacement in _TYPOGRAPHY_RULES:
        text = pattern.sub(replacement, text)
    return text.strip()


# SENTENCES ----------------------------------------------------------------------------------------
#
# The corpus stores one paragraph per .txt file. The classifiers are trained and evaluated on
# several views of the same paragraph: the whole paragraph, single sentences (single_sentences),
# and prefixes made of the first k sentences, k = 1, 2, 3, ... (sentence_prefixes).
#
# KEY ANALYSIS: F1 AS A FUNCTION OF THE NUMBER OF SENTENCES
#
# For each k in 1, ..., K, build the view "first k sentences" of every test paragraph, score it
# with each fitted classifier, and plot the test F1 against k, with one line per classifier and the
# whole paragraph as the last point on the x-axis. The curve answers the question "from how many
# sentences on does detection become reliable?", and it compares directly with the length effects
# reported by commercial detectors such as Pangram.
#
# Two rules keep this curve honest.
#
#     1. Split the data by paragraph, never by sentence. Every view of a paragraph, and of its AI
#        counterparts (which share the same text_id), must fall on the same side of the train/test
#        split: use GroupKFold or GroupShuffleSplit with groups = text_id. Otherwise the model sees
#        the test paragraph through its other sentences, and the F1 is overstated.
#     2. Compare like with like. The human paragraph and its AI counterparts are truncated to the
#        same k, so that length itself cannot reveal the label.
#
#
# The splitter is a light rule-based one, for English and French, because it needs no download
# (nltk punkt) in Colab. It breaks after ".", "!", "?" or "…", possibly followed by a closing quote
# or bracket, when the next word starts with an upper-case letter, a digit or an opening quote or
# bracket. French typography puts a space, often a non-breaking one, before the closing « », so the
# closing quote may also follow the punctuation after one space ("fini. » Puis"). The full stops
# of abbreviations are masked first, so that they never end a sentence.

_ABBREVIATIONS = ["e.g.", "i.e.", "U.S.", "U.K.", "Inc.", "Ltd.", "Co.", "vs.", "etc."]
# Titles before a name; "M." and "MM." (Monsieur, Messieurs), "Me" (Maître) and "Pr" (Professeur)
# are frequent in Le Monde.
_TITLES = re.compile(r"\b(Mr|Mrs|Ms|Dr|Prof|St|M|MM|Mgr|Me|Pr)\.(?=\s)")
_SENTENCE_END = re.compile(
    r"(?:(?<=[.!?…])|(?<=[.!?…][\"'»”’)\]])|(?<=[.!?…]\s[»\"”]))"
    r"\s+(?=[\"'«“(\[]?\s?[A-ZÀ-Ý0-9])"
)
# A placeholder for a masked full stop; it never occurs in a news text.
_MASKED_DOT = "<DOT>"


def _mask_abbreviations(text: str) -> str:
    """Replace the full stop of every title and abbreviation with a placeholder."""
    masked = _TITLES.sub(rf"\1{_MASKED_DOT}", text)
    for abbreviation in _ABBREVIATIONS:
        masked = masked.replace(abbreviation, abbreviation.replace(".", _MASKED_DOT))
    return masked


def _prefix_rows(fields: dict[str, Any], max_k: int) -> list[dict[str, Any]]:
    """Return the rows of one text for k = 1, ..., max_k and for the full text."""
    sentences = split_sentences(fields["text"])
    views = [(k, " ".join(sentences[:k])) for k in range(1, min(max_k, len(sentences)) + 1)]
    views.append(("full", fields["text"]))
    return [{**fields, "k": k, "n_sentences": len(sentences), "text": text} for k, text in views]


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences, in English or in French."""
    sentences = _SENTENCE_END.split(_mask_abbreviations(text).strip())
    return [
        sentence.replace(_MASKED_DOT, ".").strip() for sentence in sentences if sentence.strip()
    ]


def cut_to_length(text: str, n_words: int, low: int, high: int) -> str | None:
    """Return the leading sentences of the text whose length is closest to `n_words` words.

    A human text is the opening of an article, cut at a paragraph or sentence break, so it stops
    in the middle of the story. A generator asked for an opening still closes it with a summing-up
    sentence, which would reveal the label. Each AI text is therefore written longer than its
    human counterpart and cut here, at the sentence break closest to the human length. Only the
    cuts between `low` and `high` words, the range of the human texts, are considered, so that the
    length of an AI text never falls outside it. On a tie, the shorter cut is kept. Return None
    when no cut falls in the range.
    """
    sentences = split_sentences(text)
    lengths = [word_count(sentence) for sentence in sentences]
    cumulative = [sum(lengths[: k + 1]) for k in range(len(lengths))]
    candidates = [k for k, total in enumerate(cumulative) if low <= total <= high]
    if not candidates:
        return None
    best = min(candidates, key=lambda k: abs(cumulative[k] - n_words))
    return " ".join(sentences[: best + 1])


def sentence_prefixes(corpus: pd.DataFrame, max_k: int = 10) -> pd.DataFrame:
    """Return the first k sentences of every text, for k = 1, ..., max_k.

    A text with fewer than k sentences is skipped for that k, so that every
    point of the F1-by-k curve rests on texts that genuinely have k sentences.

    Parameters
    ----------
    corpus : DataFrame
        One row per text, with at least the columns ``text_id``, ``source``,
        ``label`` and ``text``.
    max_k : int
        Largest number of sentences in a prefix.

    Returns
    -------
    DataFrame
        One row per (text, k), with every column of ``corpus``, ``text``
        truncated to the first k sentences, ``k``, and ``n_sentences`` (the
        number of sentences of the full text). The full text is kept as an extra
        row with ``k = "full"``.
    """
    rows = [
        row
        for record in corpus.itertuples(index=False)
        for row in _prefix_rows(record._asdict(), max_k)
    ]
    return pd.DataFrame(rows)


def single_sentences(corpus: pd.DataFrame) -> pd.DataFrame:
    """Return one row per sentence, with its position in the paragraph (from 1)."""
    rows = [
        {**record._asdict(), "position": position, "text": sentence}
        for record in corpus.itertuples(index=False)
        for position, sentence in enumerate(split_sentences(record.text), start=1)
    ]
    return pd.DataFrame(rows)


def sentence_table(corpus: pd.DataFrame) -> pd.DataFrame:
    """Return one row per sentence, the table from which the features are computed.

    The sentences are always split by split_sentences, never by spaCy: on 19 November 2026, spaCy
    cut the texts that start inside a quotation into fragments ('Sustainia"', '", assure François
    Bayrou.'), and these texts are all human, so its errors would have depended on the label.

    Returns
    -------
    DataFrame
        One row per sentence, with the columns of ``corpus`` except ``n_words`` (which counts the
        words of the whole text), ``text`` holding the sentence, ``position`` (from 1) and
        ``n_sentences`` (the number of sentences of the whole text).
    """
    sentences = single_sentences(corpus.drop(columns="n_words"))
    return sentences.assign(
        n_sentences=sentences.groupby(["source", "text_id"])["position"].transform("max")
    )


# HUMAN TEXTS --------------------------------------------------------------------------------------
#
# The rules that 1_build_human_corpus.py applies to the scraped BBC and Le Monde articles.

# Lines of the scraped BBC page that are not part of the article: notices about
# embedded media, links to follow the BBC, timestamps, bullets and phone lines.
BBC_JUNK = re.compile(
    r"cannot be displayed|can not be played|not responsible for the content"
    r"|^Follow |^Last updated|^•|^Listen to|contact number"
)

# Le Monde articles often open with the caption of the photo and its credit,
# e.g. "… à Tokyo. TORU YAMANAKA / AFP Mayfair, quartier …". Everything up to the
# credit (a name, then "/ AGENCY" or "POUR « LE MONDE »", or an agency first,
# then a name) is cut, provided that the credit sits within the first 500
# characters, right after the end of a sentence.
_NAME = r"(?:[A-ZÀ-Ý][\w'’.\-]*\s?){1,5}"
_AGENCY = r"[A-Z][A-ZÀ-Ý'’.\-]*(?:\s+(?:[A-ZÀ-Ý'’.\-]+|[«\"]\s?LE MONDE\s?[»\"]))*"
_FOR_LE_MONDE = r"POUR\s+[«\"]\s?LE MONDE\s?[»\"]"
_AGENCY_FIRST = rf"(?:AFP|AP|REUTERS|EPA|SIPA)\s?/\s?(?:©\s?)?{_NAME}(?:\s?/\s?{_NAME})?"
MLSUM_CREDIT = re.compile(
    rf"^.{{0,500}}?[.)]\s+"
    rf"(?:{_NAME}\s*(?:/\s*{_AGENCY}|{_FOR_LE_MONDE})|{_AGENCY_FIRST})"
    r"\s+(?=[A-ZÀ-Ý«\"])"
)
# MLSUM flattens each article into one line, so a crosshead or a caption runs
# into the next sentence: "ses auditions. Guerres de chefferie La commission
# évoque". Such a junction shows up as a word that opens French sentences but
# is almost never capitalised inside one, preceded by a lower-case word. The
# list was drawn on 15 November 2026 from 30,000 MLSUM articles: each word
# opens at least 100 sentences and appears capitalised after a lower-case word
# less than 3% as often (words that also open titles of works, such as "Un",
# "Je" or "Et", were left out).
_FR_STARTERS = (
    "Il|Ils|Elle|Elles|Mais|Cela|Selon|Ainsi|Pourtant|Puis|Ensuite|Désormais|Donc"
    "|Notamment|Parfois|Quant|Aujourd|Lorsque|Parce|Enfin|Surtout|Certains|Certaines"
)
# Some captions keep a credit that MLSUM_CREDIT cannot recognise: a bare name
# ("… à Paris, en 2016. Edouard Caupeil Le parrain de …"), "DR" or "D.R."
# (droits réservés), an upper-case word ("REUTERS Le 1er septembre"), a "©"
# notice, or a name followed by "pour Le Monde". Such a credit shows up, within
# the first 400 characters, as a run of capitalised words after the end of a
# sentence (or alone at the very start, ending with a full stop), followed by
# a word that opens a sentence. Articles that match are discarded. A name run
# needs two words at least, must not start with a particle or a sentence
# opener and must not end with a particle, so that ". Marine Le Pen a annoncé",
# ". Pourquoi Marine Le Pen" and ". La France insoumise" do not match. On 40
# matches drawn at random, 37 were captions.
_PARTICLE = (
    r"(?:Le|La|Les|L|De|Du|Des|Van|Von|Di|Da|Al|El|Un|Une|En|Au|Aux|A|À"
    r"|Pour|Pourquoi|Si|Mais|Et|Or|Car|Quand|Comme|Avec|Sans|Depuis|Après|Avant|Dans|Sur|Chez"
    rf"|{_FR_STARTERS})\b"
)
_NAME_START = rf"(?!{_PARTICLE})[A-ZÀ-Ý][\w'’.\-]+"
_NAME_NEXT = r"(?:[A-ZÀ-Ý][\w'’.\-]+|/|&|-|pour\s+[«\"]\s?Le Monde\s?[»\"]|pour\s+Le Monde)"
_CREDIT = (
    r"(?:©[^.]{0,60}?|DR|D\.R\.|[A-Z][A-Z\-]+(?:\s[A-Z][A-Z\-]+)*"
    rf"|{_NAME_START}(?:\s+{_NAME_NEXT}){{1,6}}"
    r"(?<!\b(?:Le|La|De|Du|El|Al|Di|Da))(?<!\b(?:Les|Des|Van|Von)))"
)
_SENTENCE_START = r"(?:[A-ZÀ-Ý][\w\-]*\s+(?:[a-zà-ÿ]|\d)|[A-ZÀ-Ý]['’]|«|\")"
MLSUM_LEFTOVER_CREDIT = re.compile(
    rf"^(?:.{{0,400}}?[.)]\s+{_CREDIT}\.?|{_CREDIT}\.)\s+(?={_SENTENCE_START})",
    flags=re.DOTALL,
)
# The web pages of Le Monde insert links to other articles in the body ("Lire
# aussi", "Lire le décryptage", "Voir la vidéo"), often after the paywall
# notice "Article réservé à nos abonnés". The linked title runs into the next
# sentence without punctuation, so it cannot be cut out cleanly: the article
# is cut at the first insert, and trim() then keeps it only if what precedes
# reaches the minimum length.
MLSUM_LINK = re.compile(
    r"\s*(?:Article réservé à nos abonnés|\bLire\b"
    r"|\bVoir (?:aussi|la vidéo|notre|nos|le|la|les|l['’])).*",
    flags=re.DOTALL,
)

# Residues that survive the cleaning and would let a classifier spot a human
# text by its scraping noise rather than by its style. A text that contains one
# is discarded; the pool of articles is large enough to afford it. They are:
#   - two upper-case words in a row (a leftover photo credit, or a rubric such
#     as "LA LISTE DE NOS ENVIES");
#   - an agency credit ("TORU YAMANAKA / AFP", "Martin Barraud/Ojo Images"), a
#     bare agency name before a new sentence (". REUTERS Attentif", "depuis 1960
#     AFP Face", "AFP et Presse Sports La", "via Reuters C'est"), or the name of
#     a photo agency. The bare-name rule also drops a few texts that only cite
#     an agency ("a indiqué à l'agence AFP Jean-Pierre Kerloc'h", "AP McCoy"):
#     on 17 November 2026 it matched 57 of 36,022 usable Le Monde articles,
#     most of them captions, and 7 of 16,066 BBC articles;
#   - a credit anywhere in the text: "DR" or "D.R." (droits réservés, but not
#     "DR Congo"), a photographer "pour Le Monde", or "LeMonde.fr" before a
#     new sentence;
#   - a web address;
#   - a rubric label at the start, or a start in the middle of a sentence.
RESIDUE = re.compile(
    r"\b[A-ZÀ-Ý]{3,}\s+[A-ZÀ-Ý]{3,}\b"
    r"|/\s?(?:AFP|AP|REUTERS|EPA)\b"
    r"|\b(?:AFP|AP|REUTERS|EPA|SIPA|Reuters)\s?/"
    r"|[A-ZÀ-Ý][\w'’.\-]+\s?/\s?[A-ZÀ-Ý]"
    r"|(?<![’'(\w-])(?:AFP|AP|REUTERS|Reuters)(?:\s+et\s+[\w ]{1,30}?)?\s+(?=[A-ZÀ-Ý][a-zà-ÿ'’])"
    r"|\b(?:Getty|Photononstop|MAXPPP|Hans Lucas|Leemage|Bridgeman|Hemis|Picturetank)\b"
    r"|LE MONDE"
    r"|https?://|www\."
    r"|(?<![\w.])(?:DR|D\.R\.)\s+(?!Congo)"
    r"|\w\s+pour\s+[«\"]?\s?Le Monde\s?[»\"]?\s+[A-ZÀ-Ý]"
    r"|LeMonde\.fr\s+[A-ZÀ-Ý]"
    r"|^(?:Tribune|Chronique|CHRONIQUE|Editorial|Éditorial|Analyse|Lettre de)\b"
    r"|^[a-zà-ÿ]"
)
# A crosshead or caption glued to the next sentence (see _FR_STARTERS above).
GLUED_HEADING = re.compile(rf"(?<=[a-zà-ÿ0-9]) (?:{_FR_STARTERS})\b")
# Most Le Monde crossheads run into a sentence that opens with an article, a pronoun or a
# preposition ("Deux graves accidents La privatisation", "« Récurrence » Le propos", "Wikimedia On
# attribue"), or with a long quotation ("Effet domino « Un réchauffement de 2 degrés…"). These
# openers are left out of _FR_STARTERS because they also open titles of works ("Le Monde", "Les
# Misérables"), so they count here only when a lower-case word follows them, and a quotation only
# when it runs over 60 characters (not « Barkhane »). On 17 November 2026 the rule matched 7,935
# of 35,969 usable Le Monde articles, and 37 of 40 matches drawn at random were crossheads. It is
# applied to the French texts only, because in English it matches titles ("Carry On", "Disney
# Plus").
_FR_OPENERS = (
    r"Le|La|Les|Un|Une|Des|De|Du|Ce|Cet|Cette|Ces|Cela|Ceci|En|Au|Aux|Dans|Pour|Sur"
    r"|On|Si|Depuis|Après|Avec|Beaucoup|Chez|Lors|Pas|Plus|Tous|Tout|Toute|Toutes|Chaque"
)
# The crosshead ends on a lower-case word, a digit or a closing quotation mark, but not on the
# closing mark of a quoted sentence ("c'est fini. » Le président").
MLSUM_CROSSHEAD = re.compile(
    r"(?:(?<=[a-zà-ÿ0-9])|(?<=[^.!?…] »)|(?<=[^.!?…\s]»))\s+"
    rf"(?:(?:{_FR_OPENERS})\s+[a-zà-ÿ]|[LDC]['’][a-zà-ÿ]|«\s?[A-ZÀ-Ý][^»]{{60}})"
)
# A real text ends with a full stop, a question or exclamation mark, or a
# closing quote or bracket after one; a scraped one may end on a caption.
_SENTENCE_FINAL = re.compile(r"[.!?…][\"'»”’)\]]?\s?[»”]?$")
# Two identical runs of seven words reveal a caption that repeats the lede, or
# a crosshead printed twice.
_NGRAM = 7
# A BBC line without final punctuation and at most this long is a crosshead.
_MAX_CROSSHEAD_WORDS = 12


def _units(text: str) -> list[str]:
    """Return the paragraphs of a text with line breaks (BBC), or its sentences (MLSUM)."""
    if "\n" in text:
        return [unit.strip() for unit in text.split("\n")]
    return split_sentences(text)


def _has_repeated_ngram(text: str, n: int = _NGRAM) -> bool:
    """Return True when the same run of `n` words occurs twice in the text."""
    words = text.split()
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(ngrams)) < len(ngrams)


def looks_clean(text: str) -> bool:
    """Return True when the text shows none of the scraping residues described above."""
    return (
        RESIDUE.search(text) is None
        and GLUED_HEADING.search(text) is None
        and _SENTENCE_FINAL.search(text.strip()) is not None
        and not _has_repeated_ngram(text)
    )


def trim(text: str, low: int, high: int) -> str | None:
    """Keep the first units of an article, between `low` and `high` words.

    Units are paragraphs when the text has line breaks (BBC) and sentences
    otherwise (MLSUM). Empty units and BBC_JUNK lines are skipped, and the kept
    units are joined by blank lines. Return None when the leading units cannot
    reach `low` words without exceeding `high`.

    A BBC line that does not end like a sentence is a photo caption or a
    crosshead. Before the first paragraph, and when it is long (a caption), it
    is skipped. A short one after the first paragraph is a crosshead: the text
    stops there, because the next paragraphs often refer to it ("Cooper's
    trademark left hook" under the crosshead "Henry Cooper").
    """
    kept = []
    n_words = 0
    for unit in _units(text):
        if not unit or BBC_JUNK.search(unit):
            continue
        if "\n" in text and _SENTENCE_FINAL.search(unit) is None:
            if kept and word_count(unit) <= _MAX_CROSSHEAD_WORDS:
                break
            continue
        if n_words + word_count(unit) > high:
            break
        kept.append(unit)
        n_words += word_count(unit)
    if n_words < low:
        return None
    return "\n\n".join(kept)


# CORPUS -------------------------------------------------------------------------------------------
#
# load_corpus returns one row per text, with the columns text_id (shared by a human text and its AI
# counterparts), source ("human" or a generator key of MODELS in 0_config.py), label (0 for human,
# 1 for AI), language ("en" or "fr"), theme, n_words and text. The language and the theme come
# from data/metadata/human.csv. The typography is normalised (normalise_typography), and n_words
# is counted after it, since a French « » between spaces counted as a word before.

CORPUS_COLUMNS = ["text_id", "source", "label", "language", "theme", "n_words", "text"]

# Human texts that the cleaning rules missed, dropped from the analyses together with their AI
# counterparts (same text_id). Replacing them would change the sample drawn by
# 1_build_human_corpus.py, and with it every AI text.
EXCLUDED_TEXT_IDS = {
    # A photo caption, its credit and a crosshead: "Méka Brunel à Paris, le 15 avril 2014. /
    # Antoine Doyen Solides". RESIDUE looks for a credit after a letter, not after ". /".
    "fr_economy_160": "photo caption and credit left by the cleaning",
}


def _read_text(path: Path) -> dict[str, str | int]:
    """Return the id, the source, the text and the word count of one text file."""
    text = path.read_text(encoding="utf-8").strip()
    return {
        "text_id": path.stem,
        "source": path.parent.name,
        "text": text,
        "n_words": word_count(text),
    }


def _read_texts(texts_dir: Path) -> pd.DataFrame:
    """Return one row per .txt file of every source folder, in sorted order."""
    source_dirs = sorted(path for path in texts_dir.iterdir() if path.is_dir())
    return pd.DataFrame(
        [
            _read_text(path)
            for source_dir in source_dirs
            for path in sorted(source_dir.glob("*.txt"))
        ]
    )


def load_corpus(typography: bool = True) -> pd.DataFrame:
    """Return every text of data/texts/, human and AI, with its label, language and theme.

    The texts of EXCLUDED_TEXT_IDS are left out. With ``typography=False``, the texts keep the
    signs that their source wrote, which only serves to show the effect of normalise_typography.
    """
    human = pd.read_csv(config.METADATA / "human.csv", usecols=["text_id", "language", "theme"])
    corpus = (
        _read_texts(config.TEXTS)
        .loc[~pd.col("text_id").isin(list(EXCLUDED_TEXT_IDS))]
        .merge(human, on="text_id", how="left", validate="many_to_one")
        .assign(label=(pd.col("source") != config.HUMAN_SOURCE).astype(int))
    )
    if typography:
        corpus = corpus.assign(
            text=pd.col("text").map(normalise_typography),
            n_words=pd.col("text").map(word_count),
        )
    return corpus.loc[:, CORPUS_COLUMNS].reset_index(drop=True)


# OVERLAP ------------------------------------------------------------------------------------------
#
# An AI text that shares a long run of consecutive words with its human counterpart has probably
# recalled the published article rather than written a new one. Words are compared in lower case,
# without punctuation, so that a quote copied with other quotation marks still counts.


def longest_shared_run(text: str, other: str) -> int:
    """Return the number of words in the longest run of consecutive words shared by two texts."""
    words = re.findall(r"\w+", text.lower())
    other_words = re.findall(r"\w+", other.lower())
    positions: dict[str, list[int]] = {}
    for j, word in enumerate(other_words):
        positions.setdefault(word, []).append(j)
    # run[j + 1]: length of the shared run that ends at the current word of text and at word j of
    # other (longest common substring, computed word by word).
    longest = 0
    previous: dict[int, int] = {}
    for word in words:
        current = {j + 1: previous.get(j, 0) + 1 for j in positions.get(word, [])}
        longest = max([longest, *current.values()])
        previous = current
    return longest


# GENERATORS ---------------------------------------------------------------------------------------
#
# Each client returns a dict with the raw text and the metadata logged by 2_generate_ai_texts.py:
# raw_text, finish_reason, input_tokens, output_tokens, reasoning_chars and served_model.
#
# The openai and anthropic SDKs are imported inside the functions that use them, because the
# notebook imports this module on Colab, where neither SDK is needed.

# The SDKs retry rate limits, overloads, 5xx answers, network errors and timeouts themselves, with
# exponential backoff. Few retries are enough, because 2_generate_ai_texts.py sends a failed text
# again in its later passes, and a timed-out call that is resent at once adds load to a busy server.
SDK_MAX_RETRIES = 1
# A reasoning model can think for minutes before it writes: on 17 November 2026, Qwen 3.8 27B on
# SSP Cloud wrote 9 to 25 tokens per second, and its prompt v5 answers averaged 7,700 tokens. The
# server also leaves some requests hanging: three calls of about 1,200 tokens ran into a timeout of
# 30 minutes and then succeeded at once when sent again. A timeout of 20 minutes, in seconds, lets
# a 10,800-token answer through at 9 tokens per second, and sends a hanging request again sooner.
OPENAI_TIMEOUT_S = 1200


# OpenAI-compatible endpoints: SSP Cloud, the PSE server (llama.cpp) and OpenAI itself. The base
# URL and the environment variable holding the key of each provider are set in OPENAI_COMPATIBLE
# (0_config.py); the keys themselves are read from .env.


@cache
def _openai_client(provider: str) -> Any:
    """Build the client of an OpenAI-compatible provider once, from its base URL and its key."""
    from openai import OpenAI

    if provider not in config.OPENAI_COMPATIBLE:
        raise ValueError(f"unknown OpenAI-compatible provider: {provider!r}")
    settings = config.OPENAI_COMPATIBLE[provider]
    base_url = settings.get("base_url") or os.environ.get(settings.get("base_url_env") or "")
    # llama-server needs no key, but the client still requires a non-empty string.
    api_key = os.environ.get(settings["key_env"]) or "none"
    return OpenAI(
        base_url=base_url, api_key=api_key, max_retries=SDK_MAX_RETRIES, timeout=OPENAI_TIMEOUT_S
    )


def list_models(provider: str) -> list[str]:
    """Return the model ids served by a provider, sorted, to check SSP Cloud's catalogue."""
    return sorted(model.id for model in _openai_client(provider).models.list())


def generate_openai_compatible(
    provider: str,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the generated text and the call metadata.

    `extra_body` is sent as is, for the settings that the OpenAI API does not define, such as the
    chat-template arguments that make Gemma 4 reason on SSP Cloud.
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    # OpenAI's recent models accept only max_completion_tokens, whereas vLLM and llama.cpp are
    # safest with max_tokens.
    limit_name = "max_completion_tokens" if provider == "openai" else "max_tokens"
    response = _openai_client(provider).chat.completions.create(
        model=model, messages=messages, extra_body=extra_body, **{limit_name: max_tokens}
    )

    choice = response.choices[0]
    message = choice.message.model_dump()
    usage = response.usage
    # vLLM and llama.cpp return the reasoning apart from the content, under `reasoning_content` or
    # `reasoning` depending on the server. It is never kept in the text; only its length is logged.
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return {
        "raw_text": choice.message.content or "",
        "finish_reason": choice.finish_reason,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_chars": len(reasoning),
        "served_model": response.model,
    }


# Gemma 4 through the native Gemini API (generateContent), on the free tier of Google AI Studio.
# The client is adapted from the Gemma client of the ideology repository (EIU extraction,
# codes/python/eiu/lib/gemma.py and 10_extract_parallel.py), which established three facts:
#   - Gemma 4 is a reasoning model whose thinking cannot be switched off. The answer comes back in
#     the parts without `thought: true` and the reasoning in the parts with it, so maxOutputTokens
#     must cover both (16,384 tokens).
#   - The free tier allows about 30 requests and 16,000 input tokens per minute. A global limiter,
#     shared by all threads, stays below both limits (25 requests and 15,000 tokens per minute by
#     default); on HTTP 429 it honours the retryDelay sent by the API.
#   - The latency is set by the thinking (tens of seconds per call), so the throughput comes from
#     many workers waiting in parallel, not from a faster loop: --workers 20 keeps 25 requests per
#     minute busy.
# Gemma takes no system instruction on this API (the OpenAI-compatible layer answered HTTP 500 and
# 503 when given one), so the system prompt is merged into the user turn. The standard library is
# enough for one POST request, which spares a dependency.

GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_RETRIES = 5
# Seconds to wait before attempt i + 1 after a 5xx answer or a network error.
GEMINI_BACKOFF_S = [10, 30, 60, 120, 240]
# The thinking makes a call last tens of seconds, and a call that uses the whole budget of 16,384
# tokens lasts several minutes, hence a long timeout.
GEMINI_TIMEOUT_S = 600

# A network error has no HTTP status; it is recorded as -1 so that it is retried like a 5xx answer.
_NETWORK_ERROR = -1
_RETRYABLE_STATUSES = (_NETWORK_ERROR, 429, 500, 503)
# The answer of the API counts tokens, but the request must be throttled before it is sent, so the
# input tokens are estimated at four characters each.
_CHARS_PER_TOKEN = 4


class RateLimiter:
    """Limit the requests and the input tokens per minute, across all threads."""

    def __init__(self, rpm: float = 25.0, tpm: float = 15000.0) -> None:
        self.interval = 60.0 / rpm
        self.tpm = tpm
        self.next_slot = time.monotonic()
        # Each entry is (timestamp, input tokens) for a request sent in the last 60 seconds.
        self.spent: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()

    def acquire(self, tokens: int) -> None:
        """Block until a request of `tokens` input tokens fits within both limits."""
        while True:
            with self.lock:
                now = time.monotonic()
                while self.spent and self.spent[0][0] <= now - 60:
                    self.spent.popleft()
                used = sum(spent_tokens for _, spent_tokens in self.spent)
                wait_rpm = self.next_slot - now
                over_tpm = bool(self.spent) and used + tokens > self.tpm
                wait_tpm = self.spent[0][0] + 60 - now if over_tpm else 0.0
                wait = max(0.0, wait_rpm, wait_tpm)
                if wait <= 0:
                    self.next_slot = max(now, self.next_slot) + self.interval
                    self.spent.append((now, tokens))
                    return
            # The lock is released while sleeping, and the wait is capped at 5 seconds so that the
            # thread re-checks the limits after other threads have moved them.
            time.sleep(min(wait, 5.0))

    def cooldown(self, seconds: float) -> None:
        """Hold every thread back for `seconds`, as the API asks after an HTTP 429."""
        with self.lock:
            self.next_slot = max(self.next_slot, time.monotonic() + seconds)


_GEMINI_LIMITER = RateLimiter()


def _retry_delay(body: str, default: float = 20.0) -> float:
    """Return the seconds the API asks to wait, read from the RetryInfo of a 429 answer."""
    try:
        for detail in json.loads(body)["error"].get("details", []):
            if "RetryInfo" in detail.get("@type", ""):
                return float(detail["retryDelay"].rstrip("s"))
    except (ValueError, KeyError, TypeError, AttributeError):
        # A body without a readable RetryInfo falls back to the default delay.
        pass
    return default


def _gemini_post(url: str, payload: dict[str, Any], api_key: str) -> tuple[int, str]:
    """Send one POST request and return its HTTP status and body, whatever the status."""
    # The key travels in a header rather than in the URL, so that it cannot end up in an error
    # message or a log.
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=GEMINI_TIMEOUT_S) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace")


def _parse_gemini_answer(answer: dict[str, Any], model: str) -> dict[str, Any]:
    """Return the text of a Gemini answer and the metadata logged for the call."""
    candidate = (answer.get("candidates") or [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    usage = answer.get("usageMetadata", {})
    finish_reason = candidate.get("finishReason")
    return {
        "raw_text": "".join(part.get("text", "") for part in parts if not part.get("thought")),
        # "STOP" is mapped to "stop" so that 2_generate_ai_texts.py accepts the text; "MAX_TOKENS"
        # means that the budget ran out, usually during the thinking.
        "finish_reason": "stop" if finish_reason == "STOP" else finish_reason,
        "input_tokens": usage.get("promptTokenCount"),
        "output_tokens": (usage.get("candidatesTokenCount") or 0)
        + (usage.get("thoughtsTokenCount") or 0),
        "thinking_tokens": usage.get("thoughtsTokenCount"),
        "reasoning_chars": sum(len(part.get("text", "")) for part in parts if part.get("thought")),
        "served_model": answer.get("modelVersion", model),
    }


def generate_gemini(model: str, system: str, user: str, max_tokens: int) -> dict[str, Any]:
    """Return the answer text and the call metadata; raise RuntimeError after the last retry.

    HTTP 429 is retried after the delay the API asks for, applied to every thread; HTTP 500 and
    503 and network errors are retried after the delays of GEMINI_BACKOFF_S. Any other status
    fails at once.
    """
    prompt = f"{system}\n\n{user}"
    url = f"{GEMINI_API}/models/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    api_key = os.environ["GEMINI_API_KEY"]

    for attempt in range(GEMINI_RETRIES + 1):
        _GEMINI_LIMITER.acquire(len(prompt) // _CHARS_PER_TOKEN)
        try:
            status, body = _gemini_post(url, payload, api_key)
        except (OSError, http.client.HTTPException) as error:
            # OSError covers URLError, timeouts and dropped connections; HTTPException covers a
            # response cut while it is read.
            status, body = _NETWORK_ERROR, repr(error)
        if status == 200:
            break
        if attempt == GEMINI_RETRIES or status not in _RETRYABLE_STATUSES:
            raise RuntimeError(f"HTTP {status}: {body[:300]}")
        if status == 429:
            _GEMINI_LIMITER.cooldown(_retry_delay(body))
        else:
            time.sleep(GEMINI_BACKOFF_S[attempt])

    return _parse_gemini_answer(json.loads(body), model)


# Claude through the official Anthropic SDK. Claude Haiku 5.5 runs adaptive thinking by default
# (effort "medium"), and the setting is kept so that the model may reason before writing, like the
# other generators. Thinking tokens are billed as output tokens. Only the `text` blocks are read
# into the text, never the thinking blocks. No sampling parameter (temperature, top_p) is sent,
# because current Claude models reject them.


@cache
def _anthropic_client() -> Any:
    """Build the Anthropic client once; the SDK reads the key from ANTHROPIC_API_KEY."""
    import anthropic

    return anthropic.Anthropic(max_retries=SDK_MAX_RETRIES)


def generate_anthropic(model: str, system: str, user: str, max_tokens: int) -> dict[str, Any]:
    """Return the generated text and the call metadata."""
    response = _anthropic_client().messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        thinking={"type": "adaptive"},
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    return {
        "raw_text": text,
        # A "refusal" is logged, and 2_generate_ai_texts.py rejects the text.
        "finish_reason": response.stop_reason,
        "input_tokens": response.usage.input_tokens,
        # The output tokens include the thinking tokens.
        "output_tokens": response.usage.output_tokens,
        # The API does not return the thinking text by default, so its length is unknown.
        "reasoning_chars": None,
        "served_model": response.model,
    }


def call_generator(model_key: str, language: str, user_prompt: str) -> dict[str, Any]:
    """Send a prompt to a generator of MODELS (0_config.py) and return its answer and metadata.

    The metadata include `seconds`, the duration of the call. For the Gemini API it includes the
    wait imposed by the rate limiter and the retries; it is logged to estimate the length of a run.
    """
    spec = config.MODELS[model_key]
    system = config.SYSTEM_PROMPT[language]
    start = time.monotonic()
    if spec["provider"] == "anthropic":
        result = generate_anthropic(spec["model"], system, user_prompt, config.MAX_OUTPUT_TOKENS)
    elif spec["provider"] == "gemini":
        result = generate_gemini(spec["model"], system, user_prompt, config.MAX_OUTPUT_TOKENS)
    else:
        result = generate_openai_compatible(
            spec["provider"],
            spec["model"],
            system,
            user_prompt,
            config.MAX_OUTPUT_TOKENS,
            spec.get("extra_body"),
        )
    return result | {"seconds": round(time.monotonic() - start, 1)}


# ANNOTATION ---------------------------------------------------------------------------------------
#
# Every sentence is tagged with spaCy (part of speech, morphological features, lemma), one model per
# language (SPACY_MODELS in 0_config.py). The sentences are split beforehand by split_sentences
# (see sentence_table), so the parser, which spaCy uses to find sentence boundaries, is switched off
# along with the named entities; the tagger, the morphologiser and the lemmatiser are enough.
#
# Loading a model takes a few seconds and several hundred megabytes, so each one is loaded once
# (get_nlp), and annotate sends all the sentences of a language to it in one stream (nlp.pipe),
# which tags them in batches. The `spacy` and `textstat` packages are imported inside the
# functions, like the API clients, so that the notebook can read the features on Colab without
# them.

SPACY_BATCH_SIZE = 256


@cache
def get_nlp(language: str) -> Any:
    """Load the spaCy model of a language once, without the parser and the named entities."""
    import spacy

    return spacy.load(config.SPACY_MODELS[language], disable=["parser", "ner"])


def annotate(sentences: pd.DataFrame) -> pd.DataFrame:
    """Return the sentence table with the counts of sentence_counts as extra columns.

    Parameters
    ----------
    sentences : DataFrame
        One row per sentence, with at least the columns ``language`` and ``text`` (see
        sentence_table).

    Returns
    -------
    DataFrame
        The rows of ``sentences``, in the same order, with one column per key of
        sentence_counts.
    """
    import textstat
    from tqdm import tqdm

    parts = []
    for language, group in sentences.groupby("language", sort=True):
        # textstat counts the syllables with the hyphenation rules of one language at a time.
        textstat.set_lang(language)
        docs = get_nlp(language).pipe(group["text"], batch_size=SPACY_BATCH_SIZE)
        counts = [
            sentence_counts(doc, language)
            for doc in tqdm(docs, total=len(group), desc=f"spaCy {language}")
        ]
        parts.append(group.join(pd.DataFrame(counts, index=group.index)))
    return pd.concat(parts).loc[sentences.index]


# FEATURES -----------------------------------------------------------------------------------------
#
# The features feed the interpretable model (penalised logistic regression), gradient boosting and
# the MLP. The TF-IDF representation used by the linear SVM is built separately, from the text of
# each view (sentence_prefixes), with scikit-learn's TfidfVectorizer.
#
# They are computed in three steps, so that the curve of F1 against the number of sentences k
# costs no more than the full texts:
#     1. sentence_counts returns, for each sentence, COUNTS only (words, commas, adverbs...), never
#        rates, together with the list of its lemmas;
#     2. prefix_counts sums the counts over the first k sentences of each text, k = 1, ..., max_k,
#        and over the whole text;
#     3. rates turns the sums into the features (rates per 100 words, means per sentence, Flesch),
#        and vocabulary_by_prefix computes the two features that cannot be summed (hapax_share and
#        mattr) from the lemmas of each prefix.
# A feature is therefore always a rate or a mean, never a raw count, and keeps the same meaning on
# a one-sentence prefix and on a full paragraph.
#
# Words are spaCy tokens that contain a letter and are not punctuation: the French elision is a
# word of its own ("l'" + "économie"), and so is the English clitic ("do" + "n't"). The count
# differs from word_count, which splits at spaces, but it is the same for human and AI texts.
#
# Everything that depends on the language is a dict keyed by the language.

# Lemmas that LLMs overuse relative to human writers (Liang et al. 2024; Kobak et al. 2025). The
# lists are a first guess: they should be revised after a first look at the corpus, on the
# training set only, so that no information leaks from the test set. Multi-word markers ("in
# addition", "par ailleurs") cannot match a single lemma; at the start of a sentence they are
# counted by CONNECTORS.
LLM_MARKER_LEMMAS = {
    "en": frozenset(
        {
            "delve",
            "tapestry",
            "intricate",
            "pivotal",
            "crucial",
            "realm",
            "landscape",
            "foster",
            "underscore",
            "showcase",
            "seamless",
            "multifaceted",
            "testament",
            "vibrant",
            "navigate",
            "nuanced",
            "comprehensive",
            "notably",
            "furthermore",
        }
    ),
    "fr": frozenset(
        {
            "crucial",
            "essentiel",
            "paysage",
            "souligner",
            "incarner",
            "illustrer",
            "témoigner",
            "dynamique",
            "inédit",
            "incontournable",
        }
    ),
}

# Connectors counted by connector_rate when they open a sentence (after a possible quote or
# bracket), followed by a space or a comma.
CONNECTORS = {
    "en": [
        "Moreover",
        "Furthermore",
        "Additionally",
        "However",
        "Overall",
        "Ultimately",
        "In addition",
        "In conclusion",
        "Notably",
        "Importantly",
    ],
    "fr": [
        "En outre",
        "Par ailleurs",
        "De plus",
        "Cependant",
        "Toutefois",
        "Néanmoins",
        "En effet",
        "Ainsi",
        "Enfin",
        "En conclusion",
    ],
}

# Parts of speech that are not words, and those left out of the lemmas (hapax_share, mattr).
_NON_WORD_POS = frozenset({"PUNCT", "SYM", "SPACE"})
_NON_LEMMA_POS = _NON_WORD_POS | {"NUM"}
# Grammatical words, counted by function_word_share: the same definition in both languages,
# where a list of stop words would differ.
_FUNCTION_POS = frozenset({"DET", "ADP", "PRON", "CCONJ", "SCONJ", "AUX", "PART"})
# English contractions, which spaCy splits from their host ("do" + "n't", "it" + "'s"). "'s" is a
# contraction only as a verb (AUX: is, has), not as the possessive (PART: the firm's). French
# elisions are compulsory, so they say nothing about style and are not counted.
_EN_CONTRACTIONS = frozenset({"n't", "'re", "'ve", "'ll", "'m", "'d"})
# An aside dash, after normalise_typography: an en dash after a space. "2017–2021" is not one.
_ASIDE_DASH = re.compile(r"(?<=\s)–")
# A long word has at least this many letters.
LONG_WORD = 7
# Width of the windows of the moving-average type-token ratio.
MATTR_WINDOW = 50
# Flesch reading ease = intercept - a * words per sentence - b * syllables per word, with the
# English coefficients of Flesch (1948) and the French ones of Kandel and Moles (1958).
FLESCH = {"en": (206.835, 1.015, 84.6), "fr": (207.0, 1.015, 73.6)}


def _is_word(token: Any) -> bool:
    """Return True for a token that contains a letter and is not punctuation."""
    return token.pos_ not in _NON_WORD_POS and any(char.isalpha() for char in token.text)


def _n_letters(token: Any) -> int:
    """Return the number of letters of a token, without apostrophes or hyphens."""
    return sum(char.isalpha() for char in token.text)


def sentence_counts(doc: Any, language: str) -> dict[str, Any]:
    """Return the additive counts of one sentence, and its lemmas.

    `doc` is one sentence, normalised by normalise_typography and tagged by get_nlp(language).
    Every value but ``lemmas`` is a count or a 0/1 indicator, so that the values of the first k
    sentences can be summed (prefix_counts). textstat must be set to the language beforehand
    (annotate does it).
    """
    import textstat

    text = doc.text
    words = [token for token in doc if _is_word(token)]
    letters = [_n_letters(token) for token in words]
    # The first word of the sentence, after a possible opening quote or bracket.
    first_word = words[0].i if words else None
    # The start of the sentence without quote or bracket, to find a connector.
    opening = text.lstrip('"( ')

    return {
        # A. Length and rhythm.
        "n_words": len(words),
        "n_letters": sum(letters),
        "n_long_words": sum(n >= LONG_WORD for n in letters),
        "n_syllables": textstat.syllable_count(text),
        # B. Vocabulary.
        "n_function_words": sum(token.pos_ in _FUNCTION_POS for token in words),
        "n_llm_markers": sum(
            token.lemma_.lower() in LLM_MARKER_LEMMAS[language] for token in words
        ),
        # C. Punctuation.
        "n_commas": text.count(","),
        "n_dashes": len(_ASIDE_DASH.findall(text)),
        "n_colons_semicolons": text.count(":") + text.count(";"),
        "n_parentheses": text.count("("),
        "n_quotes": text.count('"'),
        "ends_question_exclamation": int(text.rstrip('" )').endswith(("?", "!"))),
        # D. Style.
        # Pronouns and possessive determiners only: with the verbs ("nous avons"), the same
        # person would be counted twice.
        "n_first_person": sum(
            "1" in token.morph.get("Person") and token.pos_ in {"PRON", "DET"} for token in doc
        ),
        "n_digit_tokens": sum(any(char.isdigit() for char in token.text) for token in doc),
        # A capital letter outside the first word, and not right after a quote or a colon (the
        # start of a quotation): mostly proper nouns.
        "n_capitalised_inner": sum(
            token.text[0].isupper()
            and token.i != first_word
            and (token.i == 0 or doc[token.i - 1].text not in {'"', ":"})
            for token in words
        ),
        "n_contractions": (
            sum(
                token.text.lower() in _EN_CONTRACTIONS
                or (token.text.lower() == "'s" and token.pos_ == "AUX")
                for token in doc
            )
            if language == "en"
            else 0
        ),
        "starts_with_connector": int(
            any(opening.startswith((c + " ", c + ",")) for c in CONNECTORS[language])
        ),
        # E. Grammar.
        # spaCy tags the French "ne" and "pas" as negative adverbs: the negations are left out of
        # the adverbs and counted apart, without "ne", so that a negation counts once in French as
        # "not" does in English.
        "n_adverbs": sum(
            token.pos_ == "ADV" and "Neg" not in token.morph.get("Polarity") for token in words
        ),
        "n_negations": sum(
            "Neg" in token.morph.get("Polarity") and token.lemma_.lower() != "ne" for token in words
        ),
        # The lemmas in lower case, without punctuation, symbols and numbers.
        "lemmas": [
            token.lemma_.lower()
            for token in doc
            if token.pos_ not in _NON_LEMMA_POS and any(char.isalpha() for char in token.text)
        ],
    }


# The columns of sentence_counts that prefix_counts sums.
COUNT_COLUMNS = [
    "n_words",
    "n_letters",
    "n_long_words",
    "n_syllables",
    "n_function_words",
    "n_llm_markers",
    "n_commas",
    "n_dashes",
    "n_colons_semicolons",
    "n_parentheses",
    "n_quotes",
    "ends_question_exclamation",
    "n_first_person",
    "n_digit_tokens",
    "n_capitalised_inner",
    "n_contractions",
    "starts_with_connector",
    "n_adverbs",
    "n_negations",
]
# The columns that identify a text, kept in every table of features.
ID_COLUMNS = ["text_id", "source", "label", "language", "theme"]
# One view of a text: its first k sentences, or the whole text (full = True, k = n_sentences).
VIEW_COLUMNS = ["source", "text_id", "k"]


def prefix_counts(annotated: pd.DataFrame, max_k: int = 10) -> pd.DataFrame:
    """Return the counts of sentence_counts summed over the first k sentences of each text.

    A text with fewer than k sentences is skipped for that k, so that every point of the curve
    rests on texts that genuinely have k sentences.

    Parameters
    ----------
    annotated : DataFrame
        One row per sentence, as returned by annotate.
    max_k : int
        Largest number of sentences in a prefix.

    Returns
    -------
    DataFrame
        One row per prefix k = 1, ..., max_k of each text, plus one row for the whole text, with
        ``full`` False and True respectively. ``k`` is the number of sentences summed (the number
        of sentences of the text when ``full`` is True). The counts of COUNT_COLUMNS are summed,
        and ``n_words_squared`` sums the squared sentence lengths, from which rates derives their
        standard deviation.
    """
    ordered = annotated.sort_values(["source", "text_id", "position"]).reset_index(drop=True)
    summed = (
        ordered.assign(n_words_squared=pd.col("n_words") ** 2)
        .groupby(["source", "text_id"])[[*COUNT_COLUMNS, "n_words_squared"]]
        .cumsum()
    )
    prefixes = ordered[[*ID_COLUMNS, "position", "n_sentences"]].join(summed)
    prefixes = prefixes.rename(columns={"position": "k"})
    return pd.concat(
        [
            prefixes.loc[pd.col("k") <= max_k].assign(full=False),
            prefixes.loc[pd.col("k") == pd.col("n_sentences")].assign(full=True),
        ],
        ignore_index=True,
    )


def _window_ttrs(lemmas: list[str], window: int) -> list[float]:
    """Return the type-token ratio of every window of `window` consecutive lemmas, in order.

    The window slides one lemma at a time, and its counts are updated rather than recomputed, so
    the cost grows with the length of the text, not with its square.
    """
    if len(lemmas) < window:
        return []
    counts = Counter(lemmas[:window])
    ratios = [len(counts) / window]
    for i in range(window, len(lemmas)):
        counts[lemmas[i]] += 1
        counts[lemmas[i - window]] -= 1
        if counts[lemmas[i - window]] == 0:
            del counts[lemmas[i - window]]
        ratios.append(len(counts) / window)
    return ratios


def vocabulary_features(
    lemmas_per_sentence: list[list[str]], max_k: int, window: int = MATTR_WINDOW
) -> list[dict[str, Any]]:
    """Return hapax_share and mattr for the prefixes k = 1, ..., max_k and the whole of one text.

    Neither feature can be summed over sentences, since a lemma unique in sentence 1 may come
    back in sentence 3: they are computed on the lemmas of the whole prefix.
        hapax_share  share of the distinct lemmas that occur exactly once
        mattr        mean type-token ratio over the windows of `window` lemmas inside the prefix;
                     the plain type-token ratio when the prefix is shorter than one window
    The rows carry ``k`` only, and match the prefixes of prefix_counts on (source, text_id, k).
    """
    all_lemmas = [lemma for lemmas in lemmas_per_sentence for lemma in lemmas]
    ratios = _window_ttrs(all_lemmas, window)
    n_sentences = len(lemmas_per_sentence)
    counts: Counter[str] = Counter()
    n_lemmas = 0
    rows = []
    for k, lemmas in enumerate(lemmas_per_sentence, start=1):
        counts.update(lemmas)
        n_lemmas += len(lemmas)
        if k > max_k and k < n_sentences:
            continue
        if n_lemmas == 0:
            hapax_share = mattr = float("nan")
        else:
            hapax_share = sum(count == 1 for count in counts.values()) / len(counts)
            # The windows that lie entirely inside the first n_lemmas lemmas.
            inside = ratios[: n_lemmas - window + 1]
            mattr = sum(inside) / len(inside) if inside else len(counts) / n_lemmas
        rows.append({"k": k, "hapax_share": hapax_share, "mattr": mattr})
    return rows


def vocabulary_by_prefix(annotated: pd.DataFrame, max_k: int = 10) -> pd.DataFrame:
    """Return hapax_share and mattr for every prefix of every text (see vocabulary_features)."""
    ordered = annotated.sort_values(["source", "text_id", "position"])
    rows = [
        {"source": source, "text_id": text_id, **row}
        for (source, text_id), sentences in ordered.groupby(["source", "text_id"], sort=False)
        # Lemmas read back from Parquet are arrays: list() turns them back into lists.
        for row in vocabulary_features([list(lemmas) for lemmas in sentences["lemmas"]], max_k)
    ]
    return pd.DataFrame(rows, columns=[*VIEW_COLUMNS, "hapax_share", "mattr"])


# The features, in the order of the README, with their definition.
FEATURES = {
    # A. Length and rhythm.
    "mean_sentence_length": "mean number of words per sentence",
    "sd_sentence_length": "standard deviation of sentence length (burstiness; 0 for one sentence)",
    "mean_word_length": "mean number of letters per word",
    "share_long_words": f"share of words with {LONG_WORD} letters or more",
    # B. Vocabulary.
    "mattr": f"moving-average type-token ratio of the lemmas, over {MATTR_WINDOW}-lemma windows",
    "hapax_share": "share of the distinct lemmas that occur exactly once",
    "function_word_share": "share of grammatical words (DET, ADP, PRON, CCONJ, SCONJ, AUX, PART)",
    "llm_marker_rate": "lemmas of LLM_MARKER_LEMMAS per 100 words",
    # C. Punctuation.
    "commas_per_sentence": "number of commas per sentence",
    "dash_rate": "aside dashes per 100 words",
    "colon_semicolon_rate": "colons and semicolons per 100 words",
    "parenthesis_rate": "opening parentheses per 100 words",
    "quote_rate": "quotation marks per 100 words (reported speech is common in human news)",
    "question_exclamation_share": "share of sentences ending with ? or !",
    # D. Style.
    "first_person_rate": "first-person pronouns and possessives per 100 words",
    "digit_rate": "tokens containing a digit per 100 words (dates, amounts, scores)",
    "capitalised_rate": "capitalised words outside the start of a sentence per 100 words",
    "contraction_rate": "English contractions (n't, 's as a verb, 're, 've...) per 100 words",
    "flesch_reading_ease": "Flesch reading ease (English) or Kandel and Moles (French)",
    "connector_rate": "share of sentences starting with one of CONNECTORS",
    # E. Grammar.
    "adverb_rate": "adverbs, negations excluded, per 100 words",
    "negation_rate": "negations per 100 words (not, n't, never / pas, jamais, plus...)",
}


def rates(prefixes: pd.DataFrame) -> pd.DataFrame:
    """Turn the counts summed by prefix_counts into the features of FEATURES, but the vocabulary.

    Returns
    -------
    DataFrame
        The identifying columns of ``prefixes`` (ID_COLUMNS, k, n_sentences, full, n_words) and
        one column per feature of FEATURES, except hapax_share and mattr
        (vocabulary_by_prefix). A prefix without any word gets missing rates.
    """
    k = prefixes["k"]
    words = prefixes["n_words"].where(prefixes["n_words"] > 0)

    def per_100_words(column: str) -> pd.Series:
        return 100 * prefixes[column] / words

    # Sample variance of the sentence lengths from the sums of the lengths and of their squares:
    # (sum of x^2 - (sum of x)^2 / k) / (k - 1), set to 0 for one sentence. Rounding errors can
    # make it slightly negative, hence the clip.
    variance = (prefixes["n_words_squared"] - prefixes["n_words"] ** 2 / k) / (k - 1)
    variance = variance.where(k > 1, 0.0).clip(lower=0)
    intercept, per_sentence, per_syllable = (
        prefixes["language"].map({language: c[i] for language, c in FLESCH.items()})
        for i in range(3)
    )

    features = pd.DataFrame(
        {
            "mean_sentence_length": prefixes["n_words"] / k,
            "sd_sentence_length": variance**0.5,
            "mean_word_length": prefixes["n_letters"] / words,
            "share_long_words": prefixes["n_long_words"] / words,
            "function_word_share": prefixes["n_function_words"] / words,
            "llm_marker_rate": per_100_words("n_llm_markers"),
            "commas_per_sentence": prefixes["n_commas"] / k,
            "dash_rate": per_100_words("n_dashes"),
            "colon_semicolon_rate": per_100_words("n_colons_semicolons"),
            "parenthesis_rate": per_100_words("n_parentheses"),
            "quote_rate": per_100_words("n_quotes"),
            "question_exclamation_share": prefixes["ends_question_exclamation"] / k,
            "first_person_rate": per_100_words("n_first_person"),
            "digit_rate": per_100_words("n_digit_tokens"),
            "capitalised_rate": per_100_words("n_capitalised_inner"),
            "contraction_rate": per_100_words("n_contractions"),
            "flesch_reading_ease": intercept
            - per_sentence * prefixes["n_words"] / k
            - per_syllable * prefixes["n_syllables"] / words,
            "connector_rate": prefixes["starts_with_connector"] / k,
            "adverb_rate": per_100_words("n_adverbs"),
            "negation_rate": per_100_words("n_negations"),
        },
        index=prefixes.index,
    )
    return prefixes[[*ID_COLUMNS, "k", "n_sentences", "full", "n_words"]].join(features)


def compute_features(annotated: pd.DataFrame, max_k: int = 10) -> pd.DataFrame:
    """Return the features of every text and of its first k sentences, k = 1, ..., max_k.

    Parameters
    ----------
    annotated : DataFrame
        One row per sentence, as returned by annotate (or read back from its Parquet cache).
    max_k : int
        Largest number of sentences in a prefix.

    Returns
    -------
    DataFrame
        One row per view of a text: ID_COLUMNS; ``k``, the number of sentences of the view;
        ``n_sentences``, that of the whole text; ``full``, True for the whole text; ``n_words``;
        and one column per feature of FEATURES. Keep ``full`` True to compare the classifiers on
        the paragraphs, and ``full`` False with a given k for the curve against k.
    """
    return (
        rates(prefix_counts(annotated, max_k))
        .merge(
            vocabulary_by_prefix(annotated, max_k),
            on=VIEW_COLUMNS,
            how="left",
            validate="many_to_one",
        )
        .loc[:, [*ID_COLUMNS, "k", "n_sentences", "full", "n_words", *FEATURES]]
    )
