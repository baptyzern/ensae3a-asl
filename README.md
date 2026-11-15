# Projet ASL

## Datasets

From <https://archive.ics.uci.edu/>:

-   Consommateurs : https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
-   Champignons : https://archive.ics.uci.edu/dataset/73/mushroom
-   Être riche ou ne pas être riche, telle est la question : https://archive.ics.uci.edu/dataset/20/census+income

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

## Project: detecting LLM-generated paragraphs

We build a corpus of 2,004 human-written news paragraphs (150-300 words), half
in English (BBC News, 2017-2021) and half in French (Le Monde, 2012-2018),
spread evenly over six themes: economy, politics, health, science, culture and
sport. Eight LLMs write a counterpart of each paragraph from its title, theme
and length only. We then compare four classifiers seen in the course on the
task "human or AI?". The analyses cover the size of the training set, the
number of sentences given to the classifier, the theme, the language, and
generators unseen in training.

### Generators

| Key (`data/texts/<key>/`) | Model | Where it runs | Cost |
|---|---|---|---|
| `gemma4-26b` | Gemma 4 26B-A4B | SSP Cloud | free |
| `qwen3.6-35b` | Qwen 3.6 35B-A3B | SSP Cloud | free |
| `qwen3.8-27b` | Qwen 3.8 27B | SSP Cloud | free |
| `gemma4-31b` | Gemma 4 31B | Gemini API, free tier | free |
| `ministral3-14b` | Ministral 3 14B Reasoning (GGUF Q4_K_M) | PSE server, L4 | free |
| `llama3.1-8b` | Llama 3.1 8B Instruct (GGUF Q4_K_M) | PSE server, L4 | free |
| `gpt-6-luna` | gpt-6-luna | OpenAI API | paid, later |
| `claude-haiku-5.5` | Claude Haiku 5.5 | Anthropic API | paid, later |

Every generator may reason before writing; only the final text is kept
(`codes/textnorm.py`), and the raw output is logged in
`data/metadata/generations/<model>.jsonl`.

### Stylometric variables

Twenty candidate variables, all rates or means so that they keep their meaning
on a single sentence as on a full paragraph. We keep ten to fifteen of them.
Definitions in `codes/features.py`.

| # | Variable | Definition |
|---|---|---|
| | **A. Length and rhythm** | |
| 1 | `mean_sentence_length` | mean number of words per sentence |
| 2 | `sd_sentence_length` | standard deviation of sentence length ("burstiness": humans vary more) |
| 3 | `mean_word_length` | mean number of characters per word |
| 4 | `share_long_words` | share of words with 7 letters or more |
| | **B. Vocabulary** | |
| 5 | `mattr` | type-token ratio averaged over 50-word windows (robust to length) |
| 6 | `hapax_share` | share of word types that appear exactly once |
| 7 | `function_word_share` | share of function words (the, of, and / le, de, et) |
| 8 | `llm_marker_rate` | words that LLMs overuse (delve, pivotal, tapestry...) per 100 words |
| | **C. Punctuation** | |
| 9 | `commas_per_sentence` | commas per sentence |
| 10 | `dash_rate` | em and en dashes per 100 words |
| 11 | `colon_semicolon_rate` | colons and semicolons per 100 words |
| 12 | `parenthesis_rate` | opening parentheses per 100 words |
| 13 | `quote_rate` | quotation marks per 100 words (reported speech is common in human news) |
| 14 | `question_exclamation_share` | share of sentences ending with ? or ! |
| | **D. Style** | |
| 15 | `first_person_rate` | first-person pronouns per 100 words |
| 16 | `digit_rate` | tokens containing a digit per 100 words (dates, amounts, scores) |
| 17 | `capitalised_rate` | capitalised words not starting a sentence per 100 words (proper nouns) |
| 18 | `contraction_rate` | contractions (don't, it's / l', qu') per 100 words |
| 19 | `flesch_reading_ease` | Flesch reading-ease score (`textstat`) |
| 20 | `connector_rate` | share of sentences starting with a connector (Moreover, Furthermore / En outre, Par ailleurs) |

Optional, beyond the course: the perplexity of the text under a small language
model (GPT-2), the signal used by zero-shot detectors.

### Repository layout

| Path | Content |
|------|---------|
| `codes/` | Python modules: corpus construction, generation, segmentation, features |
| `data/texts/<source>/<text_id>.txt` | The corpus: `human/` and one folder per generator, one plain-text paragraph per file |
| `data/metadata/` | `human.csv` (theme, title, origin of each human text), `generations/<model>.jsonl` (log of every API call) |
| `notebooks/ensae3a_asl.ipynb` | The Colab notebook: reproduces every figure and table of the report, without any API call |
| `output/figures/`, `output/tables/` | Figures (PDF only) and LaTeX tables written by the notebook |
| `paper/` | The report: `main.tex` on `_template.tex`, bibliography in `references.bib` |
| `scripts/overleaf_sync.sh` | Git mirror of `paper/` (and the figures it uses) to the Overleaf project |

Every path inside a `.tex` file is written relative to the repository root,
which is also the root of the Overleaf project.

### Building the corpus

```sh
uv sync                                    # install the environment
cp .env.example .env                       # then fill in the API keys
uv run python codes/build_human_corpus.py  # sample the human texts
uv run python codes/generate_ai_texts.py --list-models sspcloud
uv run python codes/generate_ai_texts.py --model gemma4-26b --language fr --limit 2   # test run
uv run python codes/generate_ai_texts.py --model gemma4-26b --workers 4                 # full run, resumable
```

Generators are declared in `codes/config.py`. The script skips texts already
generated, so an interrupted run restarts where it stopped.

### PSE server

The PSE server (one NVIDIA L4, 24 GB) serves GGUF models with the portable
`llama-server` of llama.cpp, on `127.0.0.1` only: the generation script runs on
the server itself, from a clone of this repository, with
`PSE_BASE_URL=http://127.0.0.1:8080/v1` in its `.env`. One model is served at a
time; `--jinja` makes the server return the reasoning apart from the text, and
each of the `--parallel` slots gets `-c / --parallel` tokens of context.

```powershell
# Ministral 3 14B Reasoning (mistralai/Ministral-3-14B-Reasoning-2512-GGUF, 8.2 GB)
H:\tools\llama.cpp\llama-server.exe -m H:\models\Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf `
  -ngl 99 -c 65536 --parallel 4 --jinja --host 127.0.0.1 --port 8080
python codes/generate_ai_texts.py --model ministral3-14b --workers 4

# Llama 3.1 8B Instruct (bartowski/Meta-Llama-3.1-8B-Instruct-GGUF, 4.9 GB)
H:\tools\llama.cpp\llama-server.exe -m H:\models\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf `
  -ngl 99 -c 32768 --parallel 8 --jinja --host 127.0.0.1 --port 8080
python codes/generate_ai_texts.py --model llama3.1-8b --workers 8
```

### Compiling the report

```sh
tectonic -X compile -Z search-path=. paper/main.tex
```

Overleaf compiles the same sources with pdflatex (main document:
`paper/main.tex`).

```sh
scripts/overleaf_sync.sh status   # what is mirrored, and whether Overleaf moved
scripts/overleaf_sync.sh pull     # bring web edits back into the repository
scripts/overleaf_sync.sh push     # send the committed sources to Overleaf
```
