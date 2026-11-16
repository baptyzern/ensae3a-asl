"""
Hold the functions used by 1_build_human_corpus.py.

The module has three sections:
    TEXT NORMALISATION  normalise and word_count, applied identically to human and AI texts
    SENTENCES           split_sentences, the sentence splitter for English and French
    HUMAN TEXTS         trim and looks_clean, the cleaning rules of the BBC and Le Monde articles

The scripts import it with `from functions import ...`, codes/ being on the import path.
"""

import re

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
# the same tag, or an Open WebUI <details> block.
_REASONING = re.compile(
    r"<(think|thought|thinking)>.*?</\1>|<details type=\"reasoning\".*?</details>",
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


def word_count(text: str) -> int:
    """Return the number of whitespace-separated words in the text."""
    return len(text.split())


# SENTENCES ----------------------------------------------------------------------------------------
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


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences, in English or in French."""
    sentences = _SENTENCE_END.split(_mask_abbreviations(text).strip())
    return [
        sentence.replace(_MASKED_DOT, ".").strip() for sentence in sentences if sentence.strip()
    ]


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
#     bare agency name after a caption (". AFP Le chanteur"), or the name of a
#     photo agency;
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
    r"|[.!?]\s+(?:AFP|AP|Reuters)\s+(?=[A-ZÀ-Ý])"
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
