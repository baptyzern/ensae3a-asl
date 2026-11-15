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

We build a corpus of human-written English paragraphs on several themes, ask
seven LLMs to write a counterpart of each (same title, theme and length), and
compare four classifiers seen in the course on the task "human or AI?". The
analyses cover the size of the training set, the number of sentences given to
the classifier, the theme, generators unseen in training, and a comparison
with a commercial detector.

### Repository layout

| Path | Content |
|------|---------|
| `codes/` | Python modules: corpus construction, generation, segmentation, features |
| `data/texts/<source>/<text_id>.txt` | The corpus: `human/` and one folder per generator, one plain-text paragraph per file |
| `data/metadata/` | `human.csv` (theme, title, origin of each human text), `generations.jsonl` (log of every API call) |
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
uv run python codes/generate_ai_texts.py --model gemma4-26b --limit 5   # test run
uv run python codes/generate_ai_texts.py --model gemma4-26b             # full run, resumable
```

Generators are declared in `codes/config.py`. The script skips texts already
generated, so an interrupted run restarts where it stopped.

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
