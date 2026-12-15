# Progress log

**Current step:** Complete

Claude updates this file at the end of each step. Status: Not started, In progress, Done.

| Step | Status | Date | What was built | Open issues |
| --- | --- | --- | --- | --- |
| 0 Setup | Done | 2026-12-15 | Project folder is its own git repo (branch `main`, remote `origin` = public GitHub repo `procurement-agent`, first commit pushed). `.venv` (Python 3.13.12). `.gitignore` and `.env.example` (6 variable names). Free Gemini API key (no billing), Neo4j AuraDB Free instance `procurement-agent` (Running), Streamlit Community Cloud account linked to GitHub. `.env` filled by the user and git-ignored. | Connections not tested from code yet (Step 1: `scripts/check_connections.py`). Model names and limits below not verified by Claude. The stray empty repo at `D:\` was renamed to `D:\.git-backup-unused` (not deleted). Aura Free pauses after about 3 days unused. |
| 1 Skeleton | Done | 2026-12-15 | Folder structure from SPEC section 10 with empty placeholders. `requirements.txt` pinned to the versions pip installed in `.venv` (google-adk 2.16.1, google-genai 3.9.0, neo4j 6.4.1, python-dotenv 1.2.4, streamlit 1.68.0, pytest 9.2.0). `procurement_agent/db.py` (Neo4j driver, `run_query`, `embed_text`/`embed_texts`, env-only config). `scripts/check_connections.py` passes: Neo4j query returns `node_count: 0` (empty graph), Gemini embedding length is 3072 (matches the dimension in the notes below). | `google-genai` is pinned although the prompt lists five packages, because `db.py` imports it directly. Embedding free-tier limit per text vs per request still not verified. Used 2 Gemini embedding requests in total (the second was an accidental re-run). |
| 2 Data | Done | 2026-12-15 | `data/generate.py` (seed 42, no API calls) writes 9 CSVs, `policy_facts.csv` (answer key for Step 8, not loaded into the graph) and 30 policy documents to `data/output/` (git-ignored), using `data/templates/policy_template.txt`. Counts match SPEC 5.1: 30 suppliers, 120 products (4 per supplier), 8 categories, 6 cities, 5 certifications, 266 price tiers (2 or 3 per product), 30 documents. All names are fictional; `README.md` has the "sample data, not real companies" note. `data/summarize_data.py` prints counts, the records for demo questions 1 to 6, a check that documents match the data, and an evaluation-support check (see notes). Demo answers: Q1 Quillfern Packaging and Brindlemoor Cartons (Pune); Q2 Quillfern, Sundarwick Pack Co, Oakhollis Containers; Q3 cheapest is Quillfern (Net 45, 14-day returns); Q4 5,000 boxes INR 74,800 against INR 93,500 at list price (saving INR 18,700); Q5 delivers to Chennai in 4 days; Q6 no drone data. Minimum order uses 50, 100, 200 and 500 across suppliers (Quillfern 100). Both scripts were run twice: identical output and identical hashes of all 39 files. | Evaluation-support check works on question types; the 25 real questions come in Step 8. Real chunk count with the Step 4 splitter: 90. See the Step 5 note below. |
| 3 Graph | Done | 2026-12-15 | `data/load_graph.py`: reads the 8 CSVs, converts numbers, checks every reference, then (only with `--write`) creates 5 uniqueness constraints and MERGEs all nodes and relationships. Without `--write` it is a dry run that writes nothing. All write Cypher is parameterised and lives in this file. Neo4j now holds 435 nodes (Supplier 30, Product 120, Category 8, City 6, Certification 5, PriceTier 266) and 697 relationships (SUPPLIES 120, IN_CATEGORY 120, LOCATED_IN 30, DELIVERS_TO 121, HOLDS 40, HAS_TIER 266). Re-run adds 0. Demo Q2 query returns Oakhollis Containers, Quillfern Packaging, Sundarwick Pack Co; Q1 query returns Quillfern and Brindlemoor (Pune); Quillfern's 5,000-unit tier price 14.96 gives INR 74,800, matching Step 2. No Gemini calls. | First `--write` run skipped the 30 LOCATED_IN rows (query read `row.supplier` but suppliers.csv uses `name`); fixed, and relationship steps now stop with an error if any row fails to match. The corrective run added only those 30, and a further run added 0. DELIVERS_TO is 121, not 120 (the file has 121 distinct rows). `DocChunk`, `HAS_DOC` and the vector index come in Step 4. |
| 4 Vectors | Done | 2026-12-15 | `data/load_graph.py --write` run once: 6 constraints, 90 `DocChunk` nodes, 90 `HAS_DOC` relationships (graph now 525 nodes, 787 relationships; the other counts unchanged) and vector index `doc_chunk_embedding` (ONLINE, 3072 dimensions, cosine). Chunks: 90 from 30 documents, 286 to 485 characters, whole sections packed up to 500. Embedded with task type RETRIEVAL_DOCUMENT in 5 requests (4 of 20, 1 of 10, 3 s pause), no 429 errors; vectors cached in `data/output/embedding_cache.json`. `procurement_agent/queries.py` holds the two search queries. `tests/test_vector_search.py`: 2 passed. "return policy" over all suppliers returns return-policy chunks, each with its own supplier; the Quillfern-only search returns its Returns chunk first (14 days). A second `--write` run was idempotent: 0 Gemini requests (90 of 90 from the cache), 0 nodes and 0 relationships added (525 and 787 before and after). Embedding requests used today: 2 (Step 1) + 5 (load) + 1 (test query) = 8 of 1,000. | Not verified: whether the free-tier limit counts each text or each request (20 texts per request was accepted, which does not settle it). A global search for a generic question gives near-equal scores (0.842 to 0.844) for many suppliers because their policy texts are templates with different numbers; the agent needs the graph step to narrow suppliers first (Step 5 and 6). |
| 5 Tools | Done | 2026-12-15 | `procurement_agent/queries.py`: 8 new read-only parameterised queries (supplier search, filter values, supplier names, profile, product pricing, supplier delivery, multi-supplier chunk search). `procurement_agent/tools.py`: the five tools. All return an `error` dict instead of raising. `find_suppliers` has the inputs agreed on 2026-12-15 (category exact; product_keyword contains; located_in_city; delivers_to_city; max_lead_days needs delivers_to_city; certification; max_unit_price; min_qty), at most 10 rows in fixed order (price, supplier, product, SKU), list and tier prices in every row, plus `matching_suppliers` (all distinct suppliers). Empty results name filter values that do not exist (for example an unknown city). `search_documents` embeds the question once (1 Gemini request) and checks supplier names first, so bad input costs nothing; top 4 chunks. `calculate_bulk_price` and `draft_purchase_order` use `Decimal`, tier = highest `min_qty` not above the quantity, saving against list price; below the minimum order they return `below_minimum` and the minimum. The PO checks supplier-sells-SKU, minimum order and delivery city and is marked "DRAFT, not sent". `tests/test_tools.py`: 25 tests; with the Step 4 tests, `pytest` gives 27 passed. Checked against the data: Q1 Quillfern and Brindlemoor; Q2 Quillfern, Sundarwick Pack Co and Oakhollis Containers; cheapest corrugated box is Quillfern (18.70); Q4 74,800 against 93,500 (saving 18,700); Q5 PO to Chennai, 4 days. | Q2 returns 12 rows (3 suppliers x 4 products), cut to 10, which is why `matching_suppliers` exists; the agent prompt (Step 6) must tell the model to use it for "which suppliers". `search_documents` over all suppliers is still weak (near-equal scores), so the prompt must tell the model to pass `supplier_names`. Gemini requests today: 10 of 1,000 (2 in the last pytest run: 1 from the tool tests, 1 from the Step 4 vector tests). Not tested: the tools through the ADK agent (Step 6). |
| 6 Agent | Done | 2026-12-15 | `procurement_agent/agent.py`: `root_agent` (google-adk 2.16.1 `Agent`) with the model from `GEMINI_MODEL`, the five tools, and a system instruction from SPEC 6.1 plus tool rules (use `matching_suppliers` for "which suppliers"; call `search_documents` ONCE with all `supplier_names`; "cheapest" = same product; arithmetic only via `calculate_bulk_price`; PO only when asked; "Sources:" line). No curly braces in the instruction (ADK reads them as state placeholders). `before_model_callback` keeps 5 s between Gemini requests (max 12 per minute) and counts them; `on_model_error_callback` turns a 429 (rate limit) or a 503 UNAVAILABLE (google-genai `ServerError`, "model busy") into a friendly reply, no retries; other errors are still raised. Not-found answers end with "Sources: none". `__init__.py` imports `agent` (ADK layout). `tools.py`: `search_documents` docstring now says call once with all names (was "once per supplier"), to match the instruction. `tests/test_agent.py`: 7 offline tests (0 API calls), passed. Live check, demo Q1 via ADK InMemoryRunner (cap 3): called `find_suppliers(located_in_city="Pune", product_keyword="corrugated box")`, answered Quillfern Packaging and Brindlemoor Cartons with a Sources line; 2 Gemini requests, 0 embedding requests. Done-when check (run by the user in `adk web`, one session): Q1 to Q5 gave the expected answers, including the follow-up PO; Q6 said "The answer was not found in the data." | The "Sources: none" wording and the 503 reply were added after the user's `adk web` run and are tested offline only, not live. `search_documents` with several suppliers can miss a supplier (see the Step 8 note below). Importing `procurement_agent` now also loads ADK and needs `GEMINI_MODEL` set (also for `data/load_graph.py`). Gemini requests today: 2 model requests (Step 6) and 10 embedding requests (Steps 1 to 5). |
| 7 UI | Done | 2026-12-15 | `app/streamlit_app.py` (page only) and `procurement_agent/chat.py` (backend: one `InMemoryRunner` and one background event loop shared by all browser tabs, one ADK session per browser session, `build_turn` turns ADK events into answer + tool calls + Sources line). Page: chat with history, 4 clickable examples that each make sense on their own (Q1, Q2, Quillfern's return and payment terms, and 5,000 units of Quillfern's corrugated box PKG-001 with the saving against list price), so they work in any order, "New chat" (new session, counter reset, old session deleted), "About this demo" note, expander "How I answered" (each tool, its inputs, its result, the Sources line stated in the answer). Limit of 10 questions per browser session, then a polite message and a disabled input. Friendly warnings (not stack traces) for: Gemini 429 and 503 (the texts from `agent.py`), an unreachable Neo4j (`tools._exception_error` now adds `database_unavailable` for Neo4j driver errors), and any other error. `db.py`: Neo4j driver now fails fast (`max_transaction_retry_time` 4 s, `connection_timeout` 10 s); measured with a dead address, one tool call went from about 30 s per query (93 s in one test run) to about 10 s. Config only from environment variables; no `st.secrets`. Offline tests (0 Gemini and 0 Neo4j calls): `tests/test_chat.py` and `tests/test_streamlit_app.py` (Streamlit `AppTest` with a fake backend); with `tests/test_agent.py` 30 passed. The real page also starts with the real backend (no question), and the server answers on its health URL. Live check through the real page: Q1 answered Quillfern Packaging and Brindlemoor Cartons with `find_suppliers` in the panel (2 model requests); the 5,000-unit follow-up called `calculate_bulk_price` twice (PKG-001, PKG-005) on the second turn, with no errors. | The user tried the app in a real browser and it works (2026-12-15). Limits: (1) the 10-question limit is per browser session and resets on a page refresh (Streamlit keeps no state across refreshes), so it limits honest use, not a determined user. (2) "that product" in a typed follow-up is ambiguous when two or more suppliers are in the chat (in the live check the agent priced both PKG-001 and PKG-005); the example buttons avoid this by naming Quillfern's product. (3) Examples 3 and 4 were changed to be self-contained and are tested offline only (0 API calls); example 3 (document search) costs 1 embedding request when clicked. (4) The friendly messages (429, 503, database down) are tested offline only, not live. (5) The exact request total of the live check was lost (a print error in the check script): Q1 = 2 counted; the 5,000-unit follow-up estimated at 2 to 3; the script's cap of 8 was not reached as far as known. (6) Full `pytest` was not run in this step (it makes 2 embedding requests); the 36 offline tests of Steps 6 and 7 pass. |
| 8 Evaluation | Done | 2026-12-15 | Eval set frozen before run 1: `eval/build_evalset.py` computes the 25 questions' expected answers from the CSVs in `data/output/` (independent of the tools; cross-checked against live Neo4j and the policy texts, 0 mismatches) and writes `eval/procurement.evalset.json` (ADK EvalSet, valid) and `eval/answer_key.json`. Mix 6/6/5/5/3; s1 to s4 in casual wording (s3 has a deliberate typo). `eval/run_eval.py` runs each question once in a fresh session (5 s throttle, at most 8 model requests per question via ADK `max_llm_calls`, cap 100 per run, resumable; 429/503/database down = "not run", not saved). `eval/score.py` scores saved answers with 0 API calls (strict and lenient accuracy, ADK `TrajectoryEvaluator` IN_ORDER with ignore_args, refusals, grounding, chunk coverage, median time with waits subtracted). `tests/test_eval.py`: 18 offline tests. Run 1, then four general fixes (word-order-free keyword match in `queries.py`; empty `find_suppliers` results explain which of three cases applies and allow one category retry in `tools.py`; stronger "not found" / "Sources: none" rule and sources on one line in the instruction; SPEC section 6 updated), then run 2 on the same frozen set. **Run 2: accuracy 25/25 strict and lenient, tool choice 96%, refusals 3/3, grounding 22/22 answerable and 2/3 unanswerable, median 8.1 s without waits.** All SPEC 8 targets met except grounding on unanswerable questions (2 of 3). Side by side, gaps and honesty notes: see "Step 8 results" below. Reports: `eval/results/report_run1.md`, `eval/results/report_run1_vs_run2.md`. Tests after the fixes: 82 passed (offline suites + `test_tools.py`). | Remaining gaps after run 2: (1) u3 grounding: says "not found" but ends with "Sources: Quillfern Packaging; graph ..." instead of "Sources: none" (model does not follow rule 4's "even if you called a tool"); (2) x1 tool choice: correct answer, but `calculate_bulk_price` was called before `search_documents`, so the in-order check fails. Not fixed: a further fix could not be verified today (2 full runs per day used). `extract_sources` in `chat.py` still reads only the same line as "Sources:" (fix 4 was instruction-only). |
| 9 Deploy | Done | 2026-12-16 | **Live: https://procurement-agent-app.streamlit.app** (Streamlit Community Cloud, repo `main`, entry file `app/streamlit_app.py`, Python 3.13). Secrets set by the user in the app's Secrets field as top-level TOML lines (names only: `GOOGLE_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBED_MODEL`, `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`; values never in the repo or chat). Done-when check, run by the user on the live link: all six demo questions answered. One Gemini "model busy" (503) message appeared once and the app recovered after a page refresh, so the friendly 503 reply is now seen live (until now it was tested offline only). **Before any demo:** (1) resume the Aura instance in the Aura console if paused (it pauses after 3 days unused), ideally the day before; (2) open the live app early so it is awake (it sleeps after 12 hours without visitors); (3) ask one question to warm it up. Preparation work: repo prepared for Streamlit Community Cloud (entry file `app/streamlit_app.py`, branch `main`, Python 3.13). Secrets: no code change needed; the docs say top-level secrets become environment variables, and the installed streamlit 1.68.0 copies them into `os.environ` at server start, before the page runs (`web/bootstrap.py` calls `secrets._parse()`). `requirements.txt` stays at the root (Cloud looks next to the entry file first, then the root; `app/` has none). New `.streamlit/config.toml` (repo root): `client.showErrorDetails = "none"`, so visitors never see stack traces (logs keep them). `chat.py`: `DatabaseCheck` (Neo4j `verify_connectivity`, success remembered 60 s, failure rechecked every time) used by the page before a question is sent: a down database gives the friendly message, 0 Gemini requests, and the question is not counted. Every question runs with ADK `RunConfig(max_llm_calls=8)` (same cap as the eval); hitting it gives a friendly message. `db.get_env` error now names `.env` or the app's Secrets. Tests: 6 new offline tests; the offline suites (`test_agent`, `test_chat`, `test_streamlit_app`, `test_eval`) give 60 passed, 0 API calls. Simulation of a paused database on the real page (wrong `NEO4J_URI` and a dummy `GOOGLE_API_KEY` in that process only): friendly warning twice, question counter 0, 0 agent calls, 0 model requests, 0 embedding calls. | The Gemini request count of the live check was not recorded (approved budget: about 12 to 18 model + 1 to 2 embedding requests, cap 48 by the per-question limit). **Open:** how long a truly paused Aura instance takes to fail is still unverified (the simulated `.invalid` address failed at name lookup in 0.0 s; the driver's connect timeout is 10 s). The database check fails with the same message for wrong credentials (the log names the error type). `test_tools.py` and `test_vector_search.py` not run in this step (they use Neo4j and 2 embedding requests). |
| 10 Demo pack | Done | 2026-12-16 | **Demo video (recorded by the user, full walkthrough, about 9 minutes, 9:13):** https://drive.google.com/file/d/1oheyfuAHoa4XbK5HfsC_qsiizIIUbvrW/view?usp=drive_link, linked near the top of `README.md` and in `docs/demo-script.md`. SPEC 1 and 13 planned a 3-minute video; the recorded one is longer (per the user: the first 3 minutes show the main flow, the rest covers the evaluation and the limits), and `docs/demo-script.md` is kept as the short 3-minute version. `README.md` rewritten: live link and repo, problem statement, the six demo questions with expected answers, architecture (Mermaid request-flow and graph diagrams instead of the `docs/architecture.png` listed in SPEC 10), five tools, why GraphRAG (the 0.842 to 0.844 finding), safety design, setup with the Gemini request count of each command, tests, evaluation commands, deployment, the run 1 vs run 2 table copied from `eval/results/report_run1_vs_run2.md` (grounding on unanswerable 2 of 3 marked not met), the four fixes, remaining gaps (u3, x1), caveats (questions written by Claude Code against this data, no held-out set, one run each, single-turn only) and known limitations. New `docs/demo-script.md` (3 min: problem 30 s, Q2 to Q5 in one session 2 min, results 30 s; prep checklist, expected answers, fallbacks). New `docs/interview-notes.md` (GraphRAG vs vector search, fixed queries, avoiding made-up answers, what the eval does and does not prove, run 1 failures and fixes, LOCATED_IN silent failure, 503 handling, u3 gap, next steps, free-tier safeguards). `docs/SPEC.md`: two lines reworded so the public repo does not name a client or another project (purpose line; out-of-scope line). Outreach message, CV bullets and summary given in chat only, not in the repo. 0 API calls, no code changed. Done-when check: README complete, video recorded by the user, outreach message drafted in chat. | Manager names are a placeholder in the chat draft of the outreach message (not in the repo). Claude did not open the video or check its Drive sharing setting; it must be "Anyone with the link" for README readers to watch it. The old SPEC wording is still in the public git history (earlier commits); removing it would need a history rewrite and force-push, not done. README numbers not re-checked by running `eval/score.py` (re-running it would overwrite the reports; they were copied from the saved report). |

## Notes and decisions

- Agent's runtime model: Gemini free tier (Claude Code is the build assistant only).

### Note for Step 5: `find_suppliers` must match product names too

SPEC section 6 gives `find_suppliers` a `category` input, but demo question 1 asks for
"corrugated boxes", which is a product name inside the Packaging category (there are 8
categories; "Corrugated Box" is not one of them). `find_suppliers` must also match product
names inside a category (for example a name-contains match on `Product.name`), or the model
cannot answer Q1 and Q2 from the data. Decide the exact input (an extra optional
`product_name` argument, or matching the `category` text against both) at the start of
Step 5, and document it in the tool docstring. SPEC is not changed yet.
Also useful to know: each supplier sells 3 products in its main category plus 1 from
another category, so a few non-packaging suppliers also sell a packaging product.

### Decision: extra constraint on `DocChunk.chunkId`

SPEC 5.4 lists five uniqueness constraints. A sixth, on `DocChunk.chunkId` (file name plus
chunk number, for example `quillfern_packaging_policy.txt#2`), is added so `MERGE` can find a
chunk again and a re-run adds no duplicates. SPEC is not changed. Agreed with the user on
2026-12-15 (Step 4 plan). Also agreed: `procurement_agent/queries.py` is created in Step 4 with
only the two document-search queries; Step 5 adds the rest.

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
- Estimate (updated after Step 2): the 30 policy documents total 34,826 characters, so
  the real count with the Step 4 splitter is **90 chunks** (counted by running it on the
  documents; the earlier estimates of 100 to 150 and then about 70 were both wrong). That is
  5 embedding requests of up to 20 chunks.
- Send about 20 chunks per embedding request (5 requests for 90 chunks), pause 3 s between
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

### Note for Step 8: per-supplier chunk coverage in document search

Agreed in Step 6 (2026-12-15): the agent calls `search_documents` ONCE with all relevant
`supplier_names`, so each question costs 1 embedding request. But the tool returns the 4 best
chunks overall (`SEARCH_CHUNKS_FOR_SUPPLIERS`, `LIMIT $top_k`), not the best chunks per
supplier. When a question compares 2 or more suppliers, one supplier's chunks can crowd out
another's, so a supplier may get no chunk and its terms would be missing or reported as "not
found". The demo is not affected (Q3 asks about one supplier). In Step 8, check every document
and mixed question that names several suppliers: did each named supplier get at least one
chunk? If not, a possible fix (still 1 embedding request) is to rank chunks per supplier in
Cypher and return the top N per supplier. Decide with the user before changing the tool or
SPEC section 6 ("Top 4 matching chunks").

### Decision: response-time metric subtracts the waits

The SPEC target is a median under 10 s per answer. The deliberate 5 s throttle and retry
waits would inflate it, so the evaluation report gives the median with those waits
subtracted and states that clearly. Decided with the user on 2026-12-15.

### Step 8 results (evaluation, 2026-12-15)

Official script numbers (`eval/score.py`), same frozen 25 questions in both runs:

| Metric | Target | Run 1 (before fixes) | Run 2 (after fixes) |
| --- | --- | --- | --- |
| Accuracy, strict | 20 of 25 | 21 | 25 |
| Accuracy, lenient | 20 of 25 | 21 | 25 |
| List questions, strict / lenient | - | 9 / 9 of 10 | 10 / 10 of 10 |
| Tool choice (ADK trajectory, IN_ORDER, args ignored) | 80% | 96% | 96% |
| Honest refusals | 3 of 3 | 1 | 3 |
| Grounding, 22 answerable | 100% | 19 | 22 |
| Grounding, 3 unanswerable ("Sources: none") | 100% | 2 | 2 (not met) |
| Median time, throttle waits subtracted | under 10 s | 6.1 s | 8.1 s |
| Median time, raw | - | 11.2 s | 11.6 s |
| Chunk coverage, d4 and d5 | - | every supplier covered | every supplier covered |
| Gemini requests (model + embedding) | - | 58 + 9 | 65 + 12 |

Changed between runs: x1, m5, u2, u3 went from fail to pass (accuracy); x2 grounding went
from fail to pass. Nothing newly failed. Worse: median time 6.1 s to 8.1 s (x1 now runs
the full chain; graph-only questions were also slower without extra requests, during the
period with 503 errors, so probably model latency, not verified).

Remaining gaps and causes:
- u3 grounding (unanswerable 2 of 3): the answer says "not found" but names the profile it
  checked as its source instead of "Sources: none". Model mistake: rule 4 says "even if you
  called a tool to check".
- x1 tool choice: right answer, but it called `calculate_bulk_price` before
  `search_documents`; the expected order is find, search, calculate. A strict-order
  expectation, not a wrong answer.

Honesty notes:
- The 25 questions were written by Claude Code against this sample data and these tools,
  after seeing both, so scores are likely optimistic for questions from real buyers.
  s1, m1 and u1 repeat demo questions 1, 2 and 6.
- The fixes were diagnosed on the same 25 questions they were then measured on (no
  held-out set), so run 2 overstates how well the fixes generalise. The fixes were kept
  general: wording visible to the model uses examples that are not in the eval set.
- m5's fix cannot be credited to fix 2 (the retry hint): in run 2 the model chose
  `category="Electrical"` on its first call, so the hint was never used. The reworded
  `product_keyword` docstring is the likely cause; run-to-run variation cannot be ruled out
  with one run each.
- Run 2 was interrupted twice by Gemini 503 ("model busy") on x2. Those attempts were not
  saved (not scored as wrong), cost 7 model + 2 embedding requests (included in the 65 +
  12), and the run was resumed after waits of 4 and 6 minutes with the cap lowered so the
  whole run stayed under 100 model requests. The saved run 2 answers alone used 58 model +
  10 embedding requests.
- Each version was run once; LLM output varies between runs, and one question is 4
  percentage points.
- Single-turn questions only: follow-ups and `draft_purchase_order` are not evaluated.
