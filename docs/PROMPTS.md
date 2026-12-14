# Build prompts for Claude Code (VS Code)

Eleven steps, one Claude Code conversation per step. Claude Code reads `CLAUDE.md`
automatically, so these prompts are short: the rules and the spec are already loaded.

## Before you start

1. **Plan:** the Claude Code VS Code extension needs a paid Claude plan (Pro or higher)
   or a pay-as-you-go Anthropic Console account.
2. **Create the project folder** `procurement-agent` and copy in everything from this
   kit: `CLAUDE.md`, `.claude/settings.json` and the `docs/` folder.
3. **Open the folder in VS Code**, install the **Claude Code** extension, open the chat
   panel (the Claude icon at the top right of an open file) and sign in.
4. **Switch to Manual mode** in the chat panel, so you approve each edit and command
   before it happens. Newer versions start in auto mode, which edits without asking.
   You need to understand every change for your interview.
5. **Check that the instructions loaded:** ask "What step are we on and what are your
   rules?" Claude should answer from `CLAUDE.md` and `docs/PROGRESS.md`.

## How to run each step

- Start a **new conversation** for each step and paste that step's prompt.
- Read Claude's plan, then reply "go ahead" or ask for changes.
- Approve or reject each edit and command as it comes up.
- When Claude reports the step is done, run the command it gives you yourself, read the
  changed files, and ask "why" about anything unclear.
- Commit: `git add . && git commit -m "<message Claude suggested>"`.
- Check that Claude updated `docs/PROGRESS.md`.

---

## Step 0: Accounts and laptop setup (15 Dec)

Do these yourself first; Claude Code cannot create accounts.

- [ ] Install Python 3.11+, Git and VS Code
- [ ] Create a public GitHub repo `procurement-agent` and clone it; copy this kit into it
- [ ] Google AI Studio: create a Gemini API key; do **not** link billing; note the
      current free Flash model name and embedding model name
- [ ] Neo4j Aura: create an AuraDB **Free** instance; save the URI, username and password
      (the password is shown only once)
- [ ] Streamlit Community Cloud: sign up with GitHub
- [ ] Create `.env` in the project root yourself (never paste keys into the chat):

```
GOOGLE_API_KEY=
GEMINI_MODEL=
GEMINI_EMBED_MODEL=
NEO4J_URI=
NEO4J_USERNAME=
NEO4J_PASSWORD=
```

**Prompt:**

> We are on Step 0. Check my setup: confirm the Python version, create a virtual
> environment in `.venv`, and create `.gitignore` (Python, `.venv`, `.env`,
> `.streamlit/secrets.toml`, `data/output/`) and `.env.example` with the variable names
> from CLAUDE.md and empty values. Do not open `.env`. Tell me how to activate the
> virtual environment in my terminal.

**Done when:** `.venv` exists, `.gitignore` and `.env.example` are committed, and `.env`
is filled and not tracked by git.

---

## Step 1: Project skeleton and connection test (15–16 Dec)

> Step 1. Create the folder structure from SPEC section 10 with empty placeholder files
> where needed. Create `requirements.txt` with pinned versions of google-adk, neo4j,
> python-dotenv, streamlit and pytest. Write `procurement_agent/db.py` (Neo4j driver
> and an embedding helper, configured only from environment variables) and
> `scripts/check_connections.py` that runs one Cypher query and embeds one test sentence.
> Install the requirements, run the check, and fix any errors.

**Done when:** `python scripts/check_connections.py` prints a Neo4j result and an
embedding length.

---

## Step 2: Sample data generator (16–18 Dec)

> Step 2. Write `data/generate.py` following SPEC section 5.1 (counts, cities, categories,
> certifications, price tiers, policy documents) with random seed 42 and no LLM calls.
> Follow the data design rule: make demo questions 1 to 5 in SPEC section 7 answerable
> and include no drone products. Write outputs to `data/output/`. Also write a small
> script that prints summary counts and the records that answer demo questions 1 and 2.
> Run both and show me the summary.

**Done when:** counts match SPEC 5.1 and the summary shows valid answers to demo
questions 1 and 2.

---

## Step 3: Load the knowledge graph (18–19 Dec)

> Step 3. Write `data/load_graph.py` that creates the constraints and loads all nodes and
> relationships from `data/output/` into Neo4j using SPEC sections 5.2 and 5.3. Use MERGE
> so running twice creates no duplicates. No chunks or embeddings yet. Run it twice and
> compare node and relationship counts. Then give me 5 Cypher queries to try in the Aura
> console, including one that answers demo question 2.

**Done when:** counts match, the second run adds nothing, and the demo-question-2 query
returns the planned suppliers.

---

## Step 4: Document chunks and vector index (20–21 Dec)

> Step 4. Extend `data/load_graph.py` to split each policy document into chunks of about
> 500 characters, embed them with the model in `GEMINI_EMBED_MODEL`, store them as
> DocChunk nodes linked by HAS_DOC to their supplier, and create the vector index
> (SPEC 5.4). Pause between embedding calls for the free tier. Before running the full
> embedding job, tell me roughly how many API calls it will make and wait for my OK.
> Then write and run a test script that searches for "return policy", plus a
> graph-filtered search for one supplier.

**Done when:** the test search returns relevant chunks with the right supplier names.

---

## Step 5: The five tools (22–24 Dec)

> Step 5. Write `procurement_agent/queries.py` and `procurement_agent/tools.py`
> implementing the five tools in SPEC section 6 exactly, following the code conventions
> in CLAUDE.md. Then write `tests/test_tools.py` with at least one test per tool,
> including a below-minimum-quantity case for `calculate_bulk_price` and a not-found case.
> Run pytest and fix failures.

**Done when:** `pytest` passes for all five tools.

---

## Step 6: The ADK agent (25–26 Dec)

> Step 6. First check the installed google-adk version and how it expects an agent
> package to be laid out. Then write `procurement_agent/agent.py` and `__init__.py` with
> `root_agent` using the model in `GEMINI_MODEL`, the system instruction built from
> SPEC 6.1, and the five tools. Tell me how to start the ADK dev web UI and test it with
> the six demo questions in SPEC section 7. Run one demo question yourself first to
> confirm the agent works.

**Done when:** all six demo questions behave as SPEC section 7 expects in the ADK dev UI,
including the follow-up purchase order.

---

## Step 7: Streamlit chat UI (27–28 Dec)

> Step 7. Write `app/streamlit_app.py` meeting every UI requirement in SPEC 6.2. Run the
> ADK agent through an ADK Runner with an in-memory session service, one session per
> browser session. Show each answer with an expandable "How I answered" panel listing
> tool calls, inputs and sources. Read configuration from Streamlit secrets when
> deployed and from `.env` locally. Check the app starts without errors, then tell me
> how to run it.

**Done when:** `streamlit run app/streamlit_app.py` works locally and the panel shows
tool calls for the demo questions.

---

## Step 8: Evaluation and improvement (29–31 Dec)

> Step 8. Create `eval/procurement.evalset.json` with 25 questions matching the mix in
> SPEC section 8. Take the expected answers from the actual data in `data/output/` and
> Neo4j, and list the expected tools. Write `eval/score.py` for accuracy, refusals,
> grounding and median response time, pausing between questions for the free tier.
> Show me the plan and the expected API call count, then wait for my OK before running.
> After the run, group the failures by cause and propose the top fixes.

Then, after you approve the fixes:

> Apply the fixes we agreed, re-run the evaluation, and write a results section with
> run 1 and run 2 side by side.

**Done when:** you have results for run 1 and run 2, with the SPEC section 8 targets
met or the gap explained.

---

## Step 9: Deploy (1 Jan)

> Step 9. Prepare the repo for Streamlit Community Cloud: check `requirements.txt`, add
> any Streamlit config needed, and confirm the app reads secrets correctly. Then give me
> click-by-click deployment steps, the list of secret names to add (names only), and
> how to read the deployment logs if it fails. Do not push; I will push.

**Done when:** all six demo questions work on the live link.

---

## Step 10: README and demo pack (2–3 Jan)

> Step 10. Write `README.md` with the live link (I will paste it), a short problem
> statement, the architecture, setup steps, the evaluation results table, and known
> limitations. Then write `docs/demo-script.md`: a 3-minute video script (problem 30 s,
> demo of questions 2 to 5 for 2 min, evaluation results 30 s). Finally, draft a short
> message to the AI project managers sharing the link, repo, results and video, asking
> for a 15-minute live demo slot.

**Done when:** the README is complete, the video is recorded and the message is ready
to send.

---

## Useful extra prompts

- **Review:** "Review the files changed in this step for bugs, security issues and
  anything that breaks the spec or CLAUDE.md. Don't change anything yet; list findings."
- **Explain:** "Explain `<file>` line by line as if I'm preparing for an interview."
- **Interview practice:** "Ask me 5 interview questions about how this project works,
  one at a time, and give feedback on my answers."
- **Stuck:** "Stop. Summarise what we tried, what failed and the likely root cause
  before trying anything else."
