# Procurement Assistant Agent

An AI agent that helps business (B2B) buyers find suppliers, compare prices and draft
purchase orders. It answers by combining a Neo4j knowledge graph, supplier policy
documents (vector search) and calculation tools, using Google ADK with the Gemini API
free tier. It is a standalone portfolio project to prove AI competency (knowledge graphs,
GraphRAG, agentic AI, evaluation, deployment) to AI project managers.

- Full specification: `docs/SPEC.md` (source of truth). Before coding a step, read the
  sections of the spec that the step names.
- Step-by-step build prompts: `docs/PROMPTS.md`
- Current progress (always check this first):

@docs/PROGRESS.md

## About me

I am an AI/ML associate trained in agentic AI, GraphRAG, knowledge graphs and Google ADK.
I can read and run Python but I am still building hands-on experience. I must be able to
explain every line of this project in an interview, so clarity matters more than speed.

## How to work with me

1. Work on ONE build step at a time, in the order of `docs/PROMPTS.md`. Do not jump ahead
   or add features that are not in the spec.
2. Before editing files, give a short plan (3 to 5 bullets) and wait for my OK, unless
   I say "go ahead".
3. Keep code simple and readable: type hints, docstrings, small functions, no clever
   tricks. Explain any new concept in one or two lines.
4. After making changes, run the code and the tests yourself, fix any errors, then
   report:
   - what changed in each file and why
   - the command I can run myself to see it working
   - how you checked it against the step's "Done when" line
   - a suggested git commit message
   Do not commit or push unless I ask.
5. When something fails, find the root cause first and explain it in one line before
   fixing it.
6. Google ADK and the Gemini API change often. Before using an API you are unsure of,
   check the installed package (version and source) instead of guessing. If that is not
   enough, ask me to paste the relevant page from the official docs.
7. If the spec seems wrong or blocks progress, stop and ask before changing the
   architecture or the tech stack.
8. When a step is done, update `docs/PROGRESS.md` (status, date, what was built, open
   issues).

## Model choice

At the start of every step, before the plan, recommend which model I should use and why in one line. I switch models myself with /model. Default recommendations:
- Sonnet 5.5: Steps 0, 1, 2, 3, 4, 5, 7, 9 and 10, small fixes, explanations and reviews.
- Opus 5.5: Step 6 (building the ADK agent), Step 8 (analysing evaluation failures and planning fixes), architecture questions, and any bug still unsolved after two attempts.
If I am on a stronger model than the task needs, tell me I can switch back to Sonnet 5.5 to save my plan's usage limit.

## Hard rules

- **Secrets:** never open, print, copy or edit `.env` or `.streamlit/secrets.toml`.
  Read configuration only from environment variables. If a value is missing, tell me the
  variable name and I will add it.
- **Free only:** no paid services, paid APIs or anything that needs a credit card. Never
  link billing. Use only made-up sample data, never real company or client data.
- **Free-tier limits:** the Gemini free tier limits requests per minute and per day.
  Never call the LLM or embedding API in a loop without pauses. Ask me before running
  anything that makes more than about 20 API calls (embedding all documents, the full
  evaluation).
- **Database:** only `data/load_graph.py` writes to Neo4j. Agent tools are read-only.
  Ask me before running anything that deletes data.

## Configuration (environment variables)

`GOOGLE_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBED_MODEL`, `NEO4J_URI`, `NEO4J_USERNAME`,
`NEO4J_PASSWORD`. Locally they come from `.env` (loaded with python-dotenv); when
deployed, from Streamlit secrets. `.env.example` lists the names with empty values.

## Code conventions

- Python 3.11+, PEP 8, type hints on every function, docstrings on every public function.
- All Cypher lives in `procurement_agent/queries.py` as named, parameterised strings.
  Never build Cypher with f-strings or string concatenation.
- Tool functions never raise to the agent: catch errors and return a dict with an
  `error` message the model can read.
- Tool docstrings are written for the model: say when to use the tool, what each
  argument means and what it returns.
- Sample data uses random seed 42 so results are repeatable.
- Tests use pytest and run against the loaded sample data.

## Common commands

```bash
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_connections.py   # Neo4j + Gemini connection test
python data/generate.py               # build sample data into data/output/
python data/load_graph.py             # load graph, chunks, vector index
pytest                                # run tests
adk web                               # ADK dev UI (run from the repo root)
streamlit run app/streamlit_app.py    # chat UI
python eval/score.py                  # evaluation report
```
