# Projet ASL

## Guidelines

> The project must be completed in pairs or groups of three.
> 
> The project involves selecting a dataset that interests you and applying machine learning and data visualization methods covered in lectures and labs.
> 
> ### Data
>
> - Choose a dataset that interests you. You must understand it and be able to explain why applying machine learning methods is relevant for this data.
> - Avoid overly simple or commonly used datasets in courses, such as MNIST, Iris, Boston Housing, etc.
> - The dataset must include at least ten variables (features) and 500 observations.
> - The supervised prediction task must be relevant for this data.
> - You can find datasets on the website: https://archive.ics.uci.edu/.
> 
> ### Methods
> 
> - Perform data preprocessing if necessary.
> - Clearly explain the criteria used to evaluate the results and their relevance.
> - Use at least four prediction methods, including:
>   - At least one interpretable method,
>   - One ensemble method,
>   - One neural network-based method.
> - Primarily use methods covered in the course, but you may include additional methods if you justify their relevance
> 
> ### Deliverables
> 
> By Decembre 23, 2026, you must submit via the provided link: A report of up to 6 pages and an executable Google Colab Notebook that reproduces the results described in the report.
> 
> ### Report
> 
> - Write the report in English or French. Be clear and concise.
> - You may use AI tools to improve your writing, but avoid generating the entire text with these tools (this is easily noticeable and will be penalized).
> - Include aesthetic graphs and tables. Each graph and table must be discussed in the report.
> - Do not include code in the report.
> - If you include mathematical formulas, write them in LaTeX and explain all notations.
> - Report format: Up to 6 pages, PDF format only, Font size 12.
> - Shorter reports will not be penalized-content matters more than length
> - Avoid high-resolution images (ideally, the file should be under 1 MB).
> - Give your project a title and include your names on the first page.
> - If any part of this project has been (or will be) used for another course, clearly state this.
> 
> ### Code
> 
> - Limit the use of AI tools to generate code. Draw inspiration from labs and adapt the code accordingly.
> - Organize your code into logical cells and add text cells to explain the purpose of each code section.
> - Add comments to clarify the code.
> 
> ### Important Dates
> 
> - November 15, 2026: Deadline to form groups. Notify me by filling out this form:https://forms.gle/DKkfmxRJzkUhZqeX8 .
> - November 30, 2026: Deadline to choose your dataset. Notify me by filling out this form:https://forms.gle/nATKLErgiuZsFSm77 .
> - December 7, 2026: Deadline to select your presentation time (10 minutes + 5 minutes for Q&amp;A). Choose a time slot from this table:https://docs.google.com/spreadsheets/d/1JxhwXhTy8V8E5jh3La5964tnL-VZyasMb 3sR68JSn7E/edit?usp=sharing .
> - December 23, 2026: Deadline to submit the report via this form: https://forms.gle/8i7od2i2ELejXtYG6

## Project: detecting LLM-generated texts

We build a corpus of 2,004 human-written news paragraphs (150-300 words), half
in English (BBC News, 2017-2021) and half in French (Le Monde, 2012-2018),
spread across six topics: economy, politics, health, science, culture and
sport. Six LLMs write a counterpart of each paragraph from its title, theme,
publication date and length only. We then compare four classifiers on the AI vs.
human-generated classification task: a penalised logistic regression, a random
forest, XGBoost and a multilayer perceptron. The analyses cover the number of
sentences given to the classifier, the language, and LLMs unseen in training.

### Models

| Key (`data/texts/<key>/`) | Model | Where it runs | Cost |
|---|---|---|---|
| `gemma4-26b` | Gemma 4 26B-A4B | SSP Cloud | free |
| `qwen3.6-35b` | Qwen 3.6 35B-A3B | SSP Cloud | free |
| `qwen3.8-27b` | Qwen 3.8 27B | SSP Cloud | free |
| `gemma4-31b` | Gemma 4 31B | Gemini API, free tier | free |
| `gpt-6-luna` | gpt-6-luna | OpenAI API | paid |
| `claude-haiku-5.5` | Claude Haiku 5.5 | Anthropic API | paid |

Each model wrote 2,004 texts, except Claude Haiku 5.5, which refused 29 prompts (1,975 texts).

Every generator may reason before writing. Only the final text is kept
(`normalise` in `codes/functions.py`), and the raw output is logged in
`data/metadata/generations/<model>.jsonl`. The prompt gives the title, the
section and the publication date of the human text, and asks for the opening
of an article 150 words longer than the human text. The answer is then cut at
the sentence break closest to the human length (`cut_to_length`), so that the
AI and human texts both stop in the middle of the story.

### Features variables

The typography of every text is normalised first (`normalise_typography`): the sources write
quotes, apostrophes and dashes differently (gpt-6-luna only curly quotes, the BBC its asides
with " - "), which would reveal the source rather than the style. Each text is split into
sentences (`split_sentences`), each sentence is tagged with spaCy (`en_core_web_sm`,
`fr_core_news_sm`), and the counts of the first k sentences are summed and turned into rates
(`codes/3_create_features.py`). Words are spaCy tokens that contain a letter: "l'économie" and
"don't" are two words each.

The script computes the 22 variables below. The notebook uses 19 of them as predictors, and
leaves out `llm_marker_rate`, `contraction_rate` and `connector_rate`.

| # | Variable | Definition |
|---|---|---|
| | **A. Length and rhythm** | |
| 1 | `mean_sentence_length` | mean number of words per sentence |
| 2 | `sd_sentence_length` | standard deviation of sentence length ("burstiness": humans vary more; 0 for one sentence) |
| 3 | `mean_word_length` | mean number of letters per word |
| 4 | `share_long_words` | share of words with 7 letters or more |
| | **B. Vocabulary** | |
| 5 | `mattr` | type-token ratio of the lemmas averaged over 50-lemma windows (robust to length) |
| 6 | `hapax_share` | share of the distinct lemmas that appear exactly once |
| 7 | `function_word_share` | share of grammatical words (determiners, prepositions, pronouns, conjunctions, auxiliaries) |
| 8 | `llm_marker_rate` | lemmas that LLMs overuse (delve, pivotal, tapestry... / crucial, paysage...) per 100 words |
| | **C. Punctuation** | |
| 9 | `commas_per_sentence` | commas per sentence |
| 10 | `dash_rate` | aside dashes per 100 words |
| 11 | `colon_semicolon_rate` | colons and semicolons per 100 words |
| 12 | `parenthesis_rate` | opening parentheses per 100 words |
| 13 | `quote_rate` | quotation marks per 100 words (reported speech is common in human news) |
| 14 | `question_exclamation_share` | share of sentences ending with ? or ! |
| | **D. Style** | |
| 15 | `first_person_rate` | first-person pronouns and possessives per 100 words |
| 16 | `digit_rate` | tokens containing a digit per 100 words (dates, amounts, scores) |
| 17 | `capitalised_rate` | capitalised words not starting a sentence per 100 words (proper nouns) |
| 18 | `contraction_rate` | English contractions (don't, it's, we're) per 100 words; 0 in French, where elisions are compulsory |
| 19 | `flesch_reading_ease` | Flesch reading ease (English) or Kandel and Moles (French) |
| 20 | `connector_rate` | share of sentences starting with a connector (Moreover, Furthermore / En outre, Par ailleurs) |
| | **E. Grammar** | |
| 21 | `adverb_rate` | adverbs, negations excluded, per 100 words |
| 22 | `negation_rate` | negations per 100 words (not, never / pas, jamais) |

### Repository layout

| Path | Content |
|------|---------|
| `codes/` | Numbered scripts, run in order (`0_config.py`, `1_build_human_corpus.py`, `2_generate_ai_texts.py`, `3_create_features.py`, `4_text_overlap.py`), and the functions they share with the notebook (`functions.py`: normalisation, sentences, cleaning rules of the human texts, corpus loading, API clients, spaCy annotation, features) |
| `data/texts/<source>/<text_id>.txt` | The corpus: `human/` and one folder per model, one text paragraph per file |
| `data/metadata/` | `human.csv` (theme, title, origin of each human text), `generations/<model>.jsonl` (log of every API call) |
| `data/features/` | `sentences.parquet` (counts and lemmas of every sentence, the spaCy cache), `features.parquet` (one row per text and per prefix of k sentences), `overlap.parquet` (longest run of words each AI text shares with its human text) |
| `notebooks/ensae3a_asl.ipynb` | The Colab notebook: reproduces every figure and table of the report |
| `output/figures/`, `output/tables/` | Figures and tables written by the notebook |
| `paper/` | Report: `main.tex`, bibliography in `references.bib` |
| `scripts/overleaf_sync.sh` | Git mirror of `paper/` (and the figures it uses) to the Overleaf project |

### Building the corpus

```sh
uv sync                                      # install the environment
cp .env.example .env                         # then fill in the API keys
uv run python codes/1_build_human_corpus.py  # sample the human texts
uv run python codes/2_generate_ai_texts.py --list-models sspcloud
uv run python codes/2_generate_ai_texts.py --model gemma4-26b --limit 12   # test run, 12 random texts
uv run python codes/2_generate_ai_texts.py --model gemma4-26b --workers 8  # full run, resumable
uv run python codes/2_generate_ai_texts.py --model gemma4-31b --workers 20 # Gemini API
uv run python codes/3_create_features.py --limit 20   # test run of the features, 20 text_ids
uv run python codes/3_create_features.py              # features of the whole corpus
uv run python codes/4_text_overlap.py                 # words each AI text shares with its human text
```

`3_create_features.py` caches the spaCy annotation in `data/features/sentences.parquet`: a
later run only tags the sentences that are new or changed (`--reannotate` tags them all again).

Models are listed in `codes/0_config.py`, which also defines two models of the PSE server
(`ministral3-14b` and `llama3.1-8b`) that are not part of the corpus. The script skips texts already
generated, so an interrupted run restarts where it stopped. Texts that failed
are tried again in up to five passes (`--passes`), five minutes apart, and a
run stops after 50 failed calls in a row (a wrong key or a server that is
down).