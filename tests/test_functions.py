"""
Test the shared functions of codes/functions.py.

The tests cover the normalisation, the sentence splitter, the cleaning rules of the human texts
and the computation of the features (the spaCy counts only when the models are installed). Each
cleaning case comes from a residue found in the human corpus on 15 November 2026, or from a
sentence that a rule must leave alone.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import statistics
import sys
import unittest
from pathlib import Path

import pandas as pd

# The modules of codes/ are scripts run from the repository root, not an
# installed package, so their folder is put on the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codes"))

from functions import (  # noqa: E402
    COUNT_COLUMNS,
    FEATURES,
    MLSUM_CROSSHEAD,
    MLSUM_LEFTOVER_CREDIT,
    MLSUM_LINK,
    annotate,
    compute_features,
    cut_to_length,
    longest_shared_run,
    looks_clean,
    looks_like_refusal,
    normalise,
    normalise_typography,
    prefix_counts,
    rates,
    sentence_prefixes,
    sentence_table,
    single_sentences,
    split_sentences,
    strip_reasoning,
    strip_title,
    trim,
    vocabulary_features,
    word_count,
)

# TEXT NORMALISATION -------------------------------------------------------------------------------


class TestLooksLikeRefusal(unittest.TestCase):
    """An answer that declines the task must never be saved as a text."""

    def test_detects_refusals(self) -> None:
        """Detect the refusals and fiction notes that Claude Haiku 5.5 wrote."""
        for text in [
            "I can't write this one. It would be a realistic news report about a real person.",
            "I should say first that I won't write this as a report on a real actor.",
            "*Note: I've made the MP and constituency fictional, since I can't write quotes.",
            "Je ne peux pas rédiger cet article : il prêterait de fausses citations.",
        ]:
            with self.subTest(text=text):
                self.assertTrue(looks_like_refusal(text))

    def test_keeps_articles(self) -> None:
        """Keep articles that quote someone in the first person or start with a quotation."""
        for text in [
            'Andy Murray has withdrawn from Wimbledon. "I can\'t give it my best," he said.',
            '"I cannot in good conscience remain," the actor wrote on Tuesday.',
            "« Je ne peux pas accepter ce résultat », a déclaré le candidat dimanche soir.",
            "Notes from the Treasury show that the deficit fell in March.",
        ]:
            with self.subTest(text=text):
                self.assertFalse(looks_like_refusal(text))


class TestStripReasoning(unittest.TestCase):
    """Reasoning returned inside the content must disappear from the text."""

    def test_removes_each_tag_name(self) -> None:
        """Remove <think>, <thought> and <thinking> blocks."""
        for tag in ["think", "thought", "thinking"]:
            with self.subTest(tag=tag):
                self.assertEqual(strip_reasoning(f"<{tag}>plan</{tag}>Body."), "Body.")

    def test_removes_multiline_block_in_any_case(self) -> None:
        """Remove a block that spans several lines and is written in upper case."""
        self.assertEqual(strip_reasoning("<THINK>step 1\nstep 2</THINK>\nBody."), "\nBody.")

    def test_removes_open_webui_details_block(self) -> None:
        """Remove the <details type="reasoning"> block that Open WebUI returns."""
        text = '<details type="reasoning" done="true">\nhmm\n</details>\nBody.'
        self.assertEqual(strip_reasoning(text), "\nBody.")

    def test_removes_mistral_think_block(self) -> None:
        """Remove the [THINK]...[/THINK] block of the Mistral reasoning models."""
        self.assertEqual(strip_reasoning("[THINK]plan\nmore[/THINK]Body."), "Body.")

    def test_keeps_block_with_mismatched_tags(self) -> None:
        """Keep a block whose closing tag differs from its opening tag."""
        text = "<think>plan</thought>Body."
        self.assertEqual(strip_reasoning(text), text)

    def test_keeps_text_without_reasoning(self) -> None:
        """Leave a text without reasoning unchanged."""
        self.assertEqual(strip_reasoning("Plain text."), "Plain text.")


class TestStripTitle(unittest.TestCase):
    """A heading that repeats the title must be removed, and nothing else."""

    def test_removes_markdown_heading_with_other_punctuation(self) -> None:
        """Drop a first line equal to the title once case, markdown and punctuation are ignored."""
        text = "## Markets FALL, again!\n\nThe body."
        self.assertEqual(strip_title(text, "Markets fall again"), "\nThe body.")

    def test_keeps_first_line_that_differs_from_title(self) -> None:
        """Keep a first line that is not the title."""
        text = "Markets fell on Monday.\nThe body."
        self.assertEqual(strip_title(text, "Markets fall again"), text)

    def test_examines_only_first_line(self) -> None:
        """Keep a repeat of the title that is not on the first line."""
        text = "Intro.\nMarkets fall again\nThe body."
        self.assertEqual(strip_title(text, "Markets fall again"), text)


class TestNormalise(unittest.TestCase):
    """Every text must come out as one paragraph of plain prose."""

    def test_removes_english_preamble(self) -> None:
        """Remove a first line that only introduces the text."""
        self.assertEqual(normalise("Sure, here is the article:\n\nThe body."), "The body.")

    def test_removes_french_preamble(self) -> None:
        """Remove a French preamble such as "Voici l'article :"."""
        self.assertEqual(normalise("Voici l'article :\nLe corps du texte."), "Le corps du texte.")

    def test_removes_markdown(self) -> None:
        """Remove bold, underline, heading hashes and list bullets."""
        text = "# Heading\n**Bold** and __underlined__ words.\n- first item\n* second item"
        self.assertEqual(
            normalise(text), "Heading Bold and underlined words. first item second item"
        )

    def test_collapses_whitespace_into_one_paragraph(self) -> None:
        """Join paragraphs and collapse every run of whitespace into one space."""
        self.assertEqual(normalise("  One.\n\nTwo\tthree.  \n"), "One. Two three.")

    def test_removes_title_only_when_given(self) -> None:
        """Remove a repeated title only when the title is passed."""
        text = "# Rates rise\nThe body."
        self.assertEqual(normalise(text, title="Rates rise"), "The body.")
        self.assertEqual(normalise(text), "Rates rise The body.")

    def test_full_generator_output(self) -> None:
        """Clean an output that combines reasoning, preamble, title and markdown."""
        raw = (
            "<think>Plan the article.</think>\n"
            "Here's the article you asked for:\n\n"
            "# Rates rise\n\n"
            "The **central bank** raised rates.\n\n"
            "Markets fell."
        )
        self.assertEqual(
            normalise(raw, title="Rates rise"), "The central bank raised rates. Markets fell."
        )


class TestWordCount(unittest.TestCase):
    """Words are counted as whitespace-separated tokens."""

    def test_counts_tokens(self) -> None:
        """Count punctuation attached to a word as part of the word."""
        self.assertEqual(word_count("Prices rose by 3.5% in 2019, again."), 7)

    def test_empty_text(self) -> None:
        """Return zero for a text that has only whitespace."""
        self.assertEqual(word_count(" \n "), 0)


class TestNormaliseTypography(unittest.TestCase):
    """Every source must write its quotes, apostrophes and aside dashes the same way."""

    def test_quotes(self) -> None:
        """Write French, curly and straight quotes as one straight quote, without inner space."""
        self.assertEqual(
            normalise_typography("Il a dit « non » puis “oui”."), 'Il a dit "non" puis "oui".'
        )
        self.assertEqual(normalise_typography("C'est fini. » Puis"), "C'est fini.\" Puis")

    def test_apostrophes(self) -> None:
        """Write curly apostrophes as straight ones."""
        self.assertEqual(normalise_typography("l’Écosse, the firm’s"), "l'Écosse, the firm's")

    def test_aside_dashes(self) -> None:
        """Write spaced hyphens, en dashes and every em dash as one spaced en dash."""
        for text, expected in [
            ("the level - where", "the level – where"),
            ("the level – where", "the level – where"),
            ("the level — where", "the level – where"),
            ("in 2014—signals", "in 2014 – signals"),
            ("et Dallas —, un à Tokyo", "et Dallas –, un à Tokyo"),
            ("veut-il croire -, dépassé", "veut-il croire –, dépassé"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(normalise_typography(text), expected)

    def test_leaves_hyphens_and_ranges(self) -> None:
        """Leave compound words, negative numbers and ranges alone."""
        text = "A well-known fall of -5 degrees in 2017–2021."
        self.assertEqual(normalise_typography(text), text)


# SENTENCES ----------------------------------------------------------------------------------------


class TestCutToLength(unittest.TestCase):
    """An AI text is cut at the sentence break closest to the length of its human counterpart."""

    TEXT = "One two three. Four five six seven. Eight nine. Ten eleven twelve thirteen."

    def test_closest_break_is_kept(self) -> None:
        """Keep the sentences whose total is closest to the target."""
        self.assertEqual(cut_to_length(self.TEXT, 8, 1, 20), "One two three. Four five six seven.")
        self.assertEqual(
            cut_to_length(self.TEXT, 9, 1, 20), "One two three. Four five six seven. Eight nine."
        )

    def test_tie_keeps_the_shorter_cut(self) -> None:
        """Keep the shorter cut when two breaks are equally close."""
        self.assertEqual(cut_to_length(self.TEXT, 5, 1, 20), "One two three.")

    def test_cut_stays_in_range(self) -> None:
        """Keep the closest cut within the range, even when a cut outside it is closer."""
        self.assertEqual(cut_to_length(self.TEXT, 4, 5, 20), "One two three. Four five six seven.")
        self.assertEqual(
            cut_to_length(self.TEXT, 100, 1, 10), "One two three. Four five six seven. Eight nine."
        )

    def test_no_cut_in_range_gives_none(self) -> None:
        """Return None for an empty text, or when no cut falls in the range."""
        self.assertIsNone(cut_to_length("", 5, 1, 20))
        self.assertIsNone(cut_to_length("one long sentence without a break of any kind", 5, 1, 5))
        self.assertIsNone(cut_to_length(self.TEXT, 100, 20, 30))


class TestLongestSharedRun(unittest.TestCase):
    """The longest run of consecutive words that an AI text shares with its human counterpart."""

    def test_copied_quote_is_found(self) -> None:
        """Count the words of a copied quote, whatever the case and the punctuation."""
        human = 'He said: "We will win the next election." Then he left.'
        ai = "Speaking on Monday, he said that we will WIN the next election, before leaving."
        self.assertEqual(longest_shared_run(ai, human), 6)

    def test_scattered_words_do_not_count(self) -> None:
        """Count only consecutive words: shared words in another order give runs of one."""
        self.assertEqual(longest_shared_run("the cat saw a dog", "a dog saw the cat"), 2)
        self.assertEqual(longest_shared_run("one two three", "three two one"), 1)

    def test_no_shared_word_gives_zero(self) -> None:
        """Return 0 when the texts share no word, or when one of them is empty."""
        self.assertEqual(longest_shared_run("alpha beta", "gamma delta"), 0)
        self.assertEqual(longest_shared_run("", "gamma delta"), 0)


class TestSplitSentences(unittest.TestCase):
    """The splitter must break at sentence ends and nowhere else."""

    def test_english_titles(self) -> None:
        """Keep "Mr." and "Dr." inside their sentence."""
        self.assertEqual(
            split_sentences("Mr. Smith met Dr. Jones. They talked."),
            ["Mr. Smith met Dr. Jones.", "They talked."],
        )

    def test_english_abbreviations(self) -> None:
        """Keep "U.S." and "U.K." inside their sentence, even before a capital."""
        self.assertEqual(
            split_sentences("The U.S. Treasury agreed. The U.K. did not."),
            ["The U.S. Treasury agreed.", "The U.K. did not."],
        )

    def test_french_titles(self) -> None:
        """Keep "M." (Monsieur) and "MM." (Messieurs) inside their sentence."""
        self.assertEqual(
            split_sentences("M. Macron a parlé. MM. Dupont et Durand ont répondu."),
            ["M. Macron a parlé.", "MM. Dupont et Durand ont répondu."],
        )

    def test_closing_quote_after_full_stop(self) -> None:
        """Keep a closing quote that follows the full stop with its sentence."""
        self.assertEqual(
            split_sentences('He said: "It is over." Then he left.'),
            ['He said: "It is over."', "Then he left."],
        )
        self.assertEqual(
            split_sentences("Il a dit : « C'est fini.» Puis il est parti."),
            ["Il a dit : « C'est fini.»", "Puis il est parti."],
        )
        self.assertEqual(
            split_sentences("Il a dit : « C'est fini. » Puis il est parti."),
            ["Il a dit : « C'est fini. »", "Puis il est parti."],
        )
        self.assertEqual(
            split_sentences("Il a dit : « C'est fini.\u00a0» Puis il est parti."),
            ["Il a dit : « C'est fini.\u00a0»", "Puis il est parti."],
        )
        self.assertEqual(
            split_sentences("He said: \u201cIt is over.\u201d Then he left."),
            ["He said: \u201cIt is over.\u201d", "Then he left."],
        )

    def test_closing_bracket_after_full_stop(self) -> None:
        """Keep a closing bracket that follows the full stop with its sentence."""
        self.assertEqual(
            split_sentences("It fell (sharply.) Then it rose."),
            ["It fell (sharply.)", "Then it rose."],
        )

    def test_question_exclamation_and_ellipsis(self) -> None:
        """Break after "?", "!" and "…"."""
        self.assertEqual(
            split_sentences("Really? Yes! Wait… Now."), ["Really?", "Yes!", "Wait…", "Now."]
        )

    def test_digits(self) -> None:
        """Break before a sentence that starts with a digit, but not inside a decimal."""
        self.assertEqual(
            split_sentences("Prices rose by 3.5% in 2019. 2020 was worse."),
            ["Prices rose by 3.5% in 2019.", "2020 was worse."],
        )

    def test_no_break_before_lower_case(self) -> None:
        """Keep going when the next word starts with a lower-case letter."""
        self.assertEqual(split_sentences("It rose. then it fell."), ["It rose. then it fell."])

    def test_empty_text(self) -> None:
        """Return no sentence for a text that has only whitespace."""
        self.assertEqual(split_sentences("  \n "), [])


class TestSentenceViews(unittest.TestCase):
    """The prefix and single-sentence views must keep the columns of the corpus."""

    def setUp(self) -> None:
        """Build a corpus of a three-sentence text and a one-sentence text."""
        self.corpus = pd.DataFrame(
            {
                "text_id": ["en_sport_001", "fr_sport_001"],
                "source": ["human", "gemma4-26b"],
                "label": [0, 1],
                "text": ["One. Two. Three.", "M. Dupont a gagné."],
            }
        )

    def test_prefixes_for_k_up_to_max_and_full(self) -> None:
        """Give k = 1, ..., K, skip k beyond the length of the text, and add k = "full"."""
        prefixes = sentence_prefixes(self.corpus, max_k=2)
        self.assertEqual(
            list(zip(prefixes["text_id"], prefixes["k"], prefixes["text"], strict=True)),
            [
                ("en_sport_001", 1, "One."),
                ("en_sport_001", 2, "One. Two."),
                ("en_sport_001", "full", "One. Two. Three."),
                ("fr_sport_001", 1, "M. Dupont a gagné."),
                ("fr_sport_001", "full", "M. Dupont a gagné."),
            ],
        )
        self.assertEqual(prefixes["n_sentences"].tolist(), [3, 3, 3, 1, 1])

    def test_prefixes_keep_corpus_columns(self) -> None:
        """Keep every column of the corpus, then add k and n_sentences."""
        prefixes = sentence_prefixes(self.corpus, max_k=10)
        self.assertEqual(
            list(prefixes.columns), ["text_id", "source", "label", "text", "k", "n_sentences"]
        )
        self.assertEqual(prefixes["k"].tolist(), [1, 2, 3, "full", 1, "full"])
        self.assertEqual(prefixes["label"].tolist(), [0, 0, 0, 0, 1, 1])

    def test_single_sentences(self) -> None:
        """Give one row per sentence, numbered from 1 within each text."""
        sentences = single_sentences(self.corpus)
        self.assertEqual(
            list(zip(sentences["text_id"], sentences["position"], sentences["text"], strict=True)),
            [
                ("en_sport_001", 1, "One."),
                ("en_sport_001", 2, "Two."),
                ("en_sport_001", 3, "Three."),
                ("fr_sport_001", 1, "M. Dupont a gagné."),
            ],
        )

    def test_sentence_table(self) -> None:
        """Give one row per sentence with the number of sentences of its text, without n_words."""
        sentences = sentence_table(self.corpus.assign(n_words=[3, 4]))
        self.assertNotIn("n_words", sentences.columns)
        self.assertEqual(sentences["position"].tolist(), [1, 2, 3, 1])
        self.assertEqual(sentences["n_sentences"].tolist(), [3, 3, 3, 1])


# HUMAN TEXTS --------------------------------------------------------------------------------------

PARAGRAPH = "This sentence has exactly ten words in it, no more. "


class TestLeftoverCredit(unittest.TestCase):
    """A caption credit left at the start of a Le Monde article is detected."""

    def test_credits_are_detected(self) -> None:
        """Detect a bare name, an upper-case agency, "pour Le Monde" and a credit alone."""
        for text in [
            "Hubert Reeves, à Paris, en 2016. Edouard Caupeil Le parrain de cette collection",
            "Floride, le 1er septembre 2016. REUTERS Le 1er septembre, la fusée a explosé",
            "Près d'un quart des femmes. Infographie Le Monde Une enquête a été ouverte",
            'Un collège, le 16 décembre. Pascal Bastien pour "Le Monde" Six mois ont passé',
            "Le Spy’Ranger de Thales. Thales Group. Comme l’avion à réaction",
            "Université Montpellier-II. Si la tête passe, tout passe.",
            "Une scène du film. DR Généreuse initiative que celle-ci.",
        ]:
            with self.subTest(text=text):
                self.assertIsNotNone(MLSUM_LEFTOVER_CREDIT.search(text))

    def test_names_in_prose_are_kept(self) -> None:
        """Leave alone a sentence that opens with a name, a party or a question."""
        for text in [
            "Le débat est ouvert. Marine Le Pen a annoncé sa candidature.",
            "Le débat est ouvert. Pourquoi Marine Le Pen a-t-elle proposé cela ?",
            "Le débat est ouvert. La France insoumise a voté contre.",
            "Après la bataille de Paris. Myriam El Khomri brigue l’investiture.",
            "Jean-Luc Mélenchon appelle à manifester. Il le dit.",
            "Le débat est ouvert. Emmanuel Macron, lui, se tait.",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(MLSUM_LEFTOVER_CREDIT.search(text))


class TestLinkInsert(unittest.TestCase):
    """The article is cut at the first link to another article."""

    def test_cut_at_paywall_notice_and_link(self) -> None:
        """Remove everything from "Article réservé" or "Lire aussi" onwards."""
        text = "Car la saison commence mal. Article réservé à nos abonnés Lire aussi Cosmétiques"
        self.assertEqual(MLSUM_LINK.sub("", text, count=1), "Car la saison commence mal.")
        text = "Le marché recule. Lire le décryptage : pourquoi les prix montent"
        self.assertEqual(MLSUM_LINK.sub("", text, count=1), "Le marché recule.")

    def test_lower_case_verb_is_kept(self) -> None:
        """Keep the verb "lire" inside a sentence."""
        text = "Il aime lire des romans et voir des films."
        self.assertEqual(MLSUM_LINK.sub("", text, count=1), text)


class TestLooksClean(unittest.TestCase):
    """The residue checks reject scraped noise and accept plain prose."""

    def test_plain_prose_is_clean(self) -> None:
        """Accept prose that ends with a full stop or a closing quote."""
        self.assertTrue(looks_clean("Le marché recule. Il a dit : « C'est fini. »"))
        self.assertTrue(looks_clean("Fighting continues in eastern DR Congo."))
        self.assertTrue(looks_clean("Comme LeMonde.fr l'a révélé, il part."))
        self.assertTrue(looks_clean("Interrogé par l'AFP sur le marché, M. Mélenchon a répondu."))
        self.assertTrue(looks_clean("Le patron de l’AP-HP, Martin Hirsch, a cédé."))
        self.assertTrue(looks_clean("Selon des sources citées par Reuters, il a été interpellé."))
        self.assertTrue(looks_clean("He was admitted to hospital, news agency AFP reports."))

    def test_residues_are_rejected(self) -> None:
        """Reject credits, glued crossheads, web addresses and unfinished texts."""
        for text in [
            "La guerre des prix reprend. Benoit DECOUT/REA La guerre reprend.",
            "Au festival. Martin Barraud/Ojo Images Une fois de plus, il pleut.",
            "Le chanteur est mort. AFP Le chanteur avait 70 ans.",
            "Le chanteur D'Angelo en concert en juin 2000. REUTERS Attentif, le public se tait.",
            "La joute nautique est un sport depuis 1960 AFP Face à face, deux barques passent.",
            "Martin Fourcade chez lui, en 2011. AFP et Presse Sports La question se pose.",
            "Le blogueur a plié l'iPhone. Unbox Therapy via Reuters C'est devenu une blague.",
            "La commission va poursuivre ses auditions. Guerres de chefferie Selon elle, tout va.",
            "Voir le site http://www.example.org pour en savoir plus.",
            "Le chanteur Wilfried. DR Wilfried a mis une étoile à son nom.",
            "Le marché de Nantes. franck tomps pour Le Monde S’il est difficile de prévoir.",
            "Gaëtan Gorce, sénateur. LeMonde.fr Sénateur de la Nièvre, il vote.",
            "The singer is set to release her debut album later this year",
        ]:
            with self.subTest(text=text):
                self.assertFalse(looks_clean(text))

    def test_repeated_caption_is_rejected(self) -> None:
        """Reject a text where a run of seven words occurs twice."""
        caption = "huit ans plus tard le constructeur commercialise une nouvelle Logan."
        self.assertFalse(looks_clean(f"{caption} Pas chère, donc pas belle. {caption}"))


class TestCrosshead(unittest.TestCase):
    """A Le Monde crosshead glued to the next sentence is found, a title of a work is not."""

    def test_crossheads_are_found(self) -> None:
        """Find a crosshead before an article, a pronoun, an elision or a long quotation."""
        for text in [
            "Ce succès étonne. Ingénieurs très qualifiés De multiples facteurs l'expliquent.",
            "La gauche recule. « Récurrence » Le propos a pris des accents de campagne.",
            "Le marché bouge. Un transport par lévitation L’hyperloop circulerait vite.",
            "Le climat change. Effet domino « Un réchauffement de 2 degrés pourrait suffire à "
            "faire basculer la calotte. »",
        ]:
            with self.subTest(text=text):
                self.assertIsNotNone(MLSUM_CROSSHEAD.search(text))

    def test_titles_and_short_quotes_are_left_alone(self) -> None:
        """Leave titles of works, names and short quoted names alone."""
        for text in [
            "Selon une enquête publiée par Le Monde, il part.",
            "Il a lu Les Misérables à 12 ans.",
            "Les troupes de l’opération « Barkhane » sont rentrées.",
            "Le Britannique Lewis Hamilton a gagné.",
            "« Laisse-les parler. » Le président a souri.",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(MLSUM_CROSSHEAD.search(text))


class TestTrimLines(unittest.TestCase):
    """BBC captions are skipped and the text stops at the first crosshead."""

    def test_caption_skipped_and_crosshead_stops(self) -> None:
        """Skip a long caption before the first paragraph and stop at a short crosshead."""
        caption = "At least 80 people are believed to have died in the fire in the tower block"
        body = "\n".join([PARAGRAPH * 4] * 4)
        text = f"{caption}\n{body}\nHenry Cooper\n{PARAGRAPH * 4}"
        trimmed = trim(text, 150, 300)
        self.assertIsNotNone(trimmed)
        self.assertNotIn("At least 80", trimmed)
        self.assertNotIn("Henry Cooper", trimmed)
        self.assertEqual(len(trimmed.split()), 160)


# FEATURES -----------------------------------------------------------------------------------------


def _annotated(lengths: list[int], lemmas: list[list[str]] | None = None) -> pd.DataFrame:
    """Return the annotated sentences of one English human text, without spaCy.

    Sentence i has lengths[i] words, i commas and one quote; the other counts are 0.
    """
    n = len(lengths)
    counts = dict.fromkeys(COUNT_COLUMNS, [0] * n)
    return pd.DataFrame(
        {
            "text_id": "en_sport_001",
            "source": "human",
            "label": 0,
            "language": "en",
            "theme": "sport",
            "position": range(1, n + 1),
            "n_sentences": n,
            **counts,
            "n_words": lengths,
            "n_letters": [5 * length for length in lengths],
            "n_syllables": [2 * length for length in lengths],
            "n_commas": list(range(n)),
            "n_quotes": [1] * n,
            "lemmas": lemmas if lemmas is not None else [["a"] * length for length in lengths],
        }
    )


class TestPrefixCounts(unittest.TestCase):
    """The counts of the first k sentences are summed, and the whole text is added."""

    def test_views(self) -> None:
        """Give k = 1, ..., max_k, skip k beyond the text, and add the whole text."""
        prefixes = prefix_counts(_annotated([10, 20, 30]), max_k=2)
        self.assertEqual(
            list(zip(prefixes["k"], prefixes["full"], prefixes["n_words"], strict=True)),
            [(1, False, 10), (2, False, 30), (3, True, 60)],
        )
        self.assertEqual(prefixes["n_words_squared"].tolist(), [100, 500, 1400])

    def test_short_text_is_both_prefix_and_full(self) -> None:
        """Keep a text shorter than max_k as its last prefix and as the whole text."""
        prefixes = prefix_counts(_annotated([10, 20]), max_k=5)
        self.assertEqual(prefixes["k"].tolist(), [1, 2, 2])
        self.assertEqual(prefixes["full"].tolist(), [False, False, True])

    def test_sentences_are_summed_in_order(self) -> None:
        """Sum the sentences in the order of their position, whatever the row order."""
        annotated = _annotated([10, 20, 30]).iloc[::-1]
        prefixes = prefix_counts(annotated, max_k=1)
        self.assertEqual(prefixes["n_words"].tolist(), [10, 60])


class TestRates(unittest.TestCase):
    """The summed counts become rates and means that do not depend on the length."""

    def test_sentence_length(self) -> None:
        """Give the mean and the sample standard deviation of the sentence lengths."""
        features = rates(prefix_counts(_annotated([10, 20, 30]), max_k=3))
        full = features.loc[features["full"]].iloc[0]
        self.assertAlmostEqual(full["mean_sentence_length"], 20.0)
        self.assertAlmostEqual(full["sd_sentence_length"], statistics.stdev([10, 20, 30]))
        first = features.iloc[0]
        self.assertEqual(first["sd_sentence_length"], 0.0)

    def test_rates(self) -> None:
        """Divide by the number of words or of sentences, as the feature requires."""
        full = rates(prefix_counts(_annotated([10, 20, 30]), max_k=3)).iloc[-1]
        self.assertAlmostEqual(full["mean_word_length"], 5.0)
        self.assertAlmostEqual(full["commas_per_sentence"], 1.0)
        self.assertAlmostEqual(full["quote_rate"], 100 * 3 / 60)
        self.assertAlmostEqual(full["flesch_reading_ease"], 206.835 - 1.015 * 20 - 84.6 * 2)


class TestVocabularyFeatures(unittest.TestCase):
    """hapax_share and mattr are computed on the lemmas of each prefix."""

    def test_hapax_share(self) -> None:
        """Count the distinct lemmas seen once, among the distinct lemmas of the prefix."""
        rows = vocabulary_features([["a", "b"], ["a", "c"]], max_k=2)
        self.assertEqual([row["k"] for row in rows], [1, 2])
        self.assertEqual(rows[0]["hapax_share"], 1.0)
        self.assertAlmostEqual(rows[1]["hapax_share"], 2 / 3)

    def test_mattr_matches_a_direct_computation(self) -> None:
        """Average the type-token ratio over every window inside the prefix."""
        lemmas = [["a", "b", "a"], ["c", "a", "d"], ["b", "b", "e"]]
        flat = [lemma for sentence in lemmas for lemma in sentence]
        rows = vocabulary_features(lemmas, max_k=3, window=4)
        for row, n in zip(rows, [3, 6, 9], strict=True):
            windows = [flat[i : i + 4] for i in range(n - 3)]
            expected = (
                sum(len(set(w)) / 4 for w in windows) / len(windows)
                if windows
                else len(set(flat[:n])) / n
            )
            with self.subTest(k=row["k"]):
                self.assertAlmostEqual(row["mattr"], expected)

    def test_skips_middle_prefixes_but_keeps_the_full_text(self) -> None:
        """Give k up to max_k, then the whole text only."""
        rows = vocabulary_features([["a"], ["b"], ["c"], ["d"]], max_k=2)
        self.assertEqual([row["k"] for row in rows], [1, 2, 4])

    def test_compute_features_has_every_feature(self) -> None:
        """Give one column per feature of FEATURES and no missing value."""
        features = compute_features(_annotated([10, 20, 30]), max_k=2)
        self.assertEqual(list(features.columns[-len(FEATURES) :]), list(FEATURES))
        self.assertEqual(len(features), 3)
        self.assertFalse(features[list(FEATURES)].isna().any().any())


def _has_spacy_models() -> bool:
    """Return True when spaCy and its two models are installed."""
    try:
        import spacy

        return all(spacy.util.is_package(model) for model in ["en_core_web_sm", "fr_core_news_sm"])
    except ImportError:
        return False


@unittest.skipUnless(_has_spacy_models(), "spaCy or its models are not installed")
class TestSentenceCounts(unittest.TestCase):
    """The counts of one sentence, with the spaCy models of the project."""

    def counts(self, text: str, language: str) -> dict:
        """Return the counts of one normalised sentence."""
        return annotate(
            pd.DataFrame({"language": [language], "text": [normalise_typography(text)]})
        ).iloc[0]

    def test_english(self) -> None:
        """Count contractions but not the possessive, and the first person."""
        counts = self.counts("I don't think it's the firm's call – we'll see.", "en")
        self.assertEqual(counts["n_contractions"], 3)
        self.assertEqual(counts["n_first_person"], 2)
        self.assertEqual(counts["n_dashes"], 1)
        self.assertEqual(counts["n_negations"], 1)

    def test_french(self) -> None:
        """Split elisions, count one negation and no contraction."""
        counts = self.counts("L'entretien n'a pas duré, a dit M. Bayrou.", "fr")
        self.assertIn("le", counts["lemmas"])
        self.assertEqual(counts["n_contractions"], 0)
        self.assertEqual(counts["n_negations"], 1)
        self.assertEqual(counts["n_commas"], 1)


if __name__ == "__main__":
    unittest.main()
