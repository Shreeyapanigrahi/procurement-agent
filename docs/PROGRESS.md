# Progress log

**Current step:** 2 (sample data generator)

Claude updates this file at the end of each step. Status: Not started, In progress, Done.

| Step | Status | Date | What was built | Open issues |
| --- | --- | --- | --- | --- |
| 0 Setup | Done | 2026-12-15 | Project folder is its own git repo (branch `main`, remote `origin` = public GitHub repo `procurement-agent`, first commit pushed). `.venv` (Python 3.13.12). `.gitignore` and `.env.example` (6 variable names). Free Gemini API key (no billing), Neo4j AuraDB Free instance `procurement-agent` (Running), Streamlit Community Cloud account linked to GitHub. `.env` filled by the user and git-ignored. | Connections not tested from code yet (Step 1: `scripts/check_connections.py`). Model names and limits below not verified by Claude. The stray empty repo at `D:\` was renamed to `D:\.git-backup-unused` (not deleted). Aura Free pauses after about 3 days unused. |
| 1 Skeleton | Done | 2026-12-15 | Folder structure from SPEC section 10 with empty placeholders. `requirements.txt` pinned to the versions pip installed in `.venv` (google-adk 2.16.1, google-genai 3.9.0, neo4j 6.4.1, python-dotenv 1.2.4, streamlit 1.68.0, pytest 9.2.0). `procurement_agent/db.py` (Neo4j driver, `run_query`, `embed_text`/`embed_texts`, env-only config). `scripts/check_connections.py` passes: Neo4j query returns `node_count: 0` (empty graph), Gemini embedding length is 3072 (matches the dimension in the notes below). | `google-genai` is pinned although the prompt lists five packages, because `db.py` imports it directly. Embedding free-tier limit per text vs per request still not verified. Used 2 Gemini embedding requests in total (the second was an accidental re-run). |
| 2 Data | Not started | | | |
| 3 Graph | Not started | | | |
| 4 Vectors | Not started | | | |
| 5 Tools | Not started | | | |
| 6 Agent | Not started | | | |
| 7 UI | Not started | | | |
| 8 Evaluation | Not started | | | |
| 9 Deploy | Not started | | | |
| 10 Demo pack | Not started | | | |

## Notes and decisions

- Agent's runtime model: Gemini free tier (Claude Code is the build assistant only).

### Models and free-tier limits

Source: the user's own Google AI Studio dashboard on 2026-12-15 (free tier, "Default Gemini
Project"). Claude did not verify these against the official docs, so recheck them if a
call fails or the numbers look different later.

| Use | Model (`.env` variable) | Free limits |
| --- | --- | --- |
| Agent / chat | `gemini-3.5-flash-lite` (`GEMINI_MODEL`) | 15 requests per minute, 500 per day |
| Embeddings | `gemini-embedding-001` (`GEMINI_EMBED_MODEL`), dimension 3072 | 100 requests per minute, 1,000 per day, 30K tokens per minute |

### Rate-limit plan (agreed 2026-12-15)

Data loading (Steps 3 and 4):
- Estimate: 30 policy documents at about 500 characters per chunk is roughly 100 to 150
  chunks. Replace with the real count after Step 2.
- Send about 20 chunks per embedding request (about 8 requests), pause 3 s between
  batches, keep under 15K tokens per minute.
- Cache embeddings on disk in `data/output/` (git-ignored), keyed by a hash of chunk text
  plus model name, so a re-run costs 0 calls.
- On a 429 error wait 10 s, 20 s, 40 s, then stop with a clear message. No endless loops.
- Tell the user the real call count before the first embedding run (CLAUDE.md rule).
- Not verified: whether the per-minute embedding limit counts each text in a batch or each
  request. Test with one small batch first. The vector index must use dimension 3072.

Evaluation (Step 8):
- About 2 to 6 model requests per question; about 76 for the 25-question set, plan for 80
  to 100 per run with retries. At most 2 full runs per day, and report the request count
  of each run.
- Enforce a gap of at least 5 s between any two Gemini requests at the model-call level
  (check the installed ADK for the right hook first), not only between questions.
- Run the agent once and score the same saved answers with both the script check and the
  tool-call check, so `adk eval` and `eval/score.py` do not double the requests. Confirm
  in the ADK source that this is possible.
- No LLM judge (SPEC uses a script check plus manual review).
- Save every answer to a file so an interrupted run resumes instead of restarting.
- Live demo: show a friendly "rate limit" message and retry after about 10 s.

### Decision: response-time metric subtracts the waits

The SPEC target is a median under 10 s per answer. The deliberate 5 s throttle and retry
waits would inflate it, so the evaluation report gives the median with those waits
subtracted and states that clearly. Decided with the user on 2026-12-15.
