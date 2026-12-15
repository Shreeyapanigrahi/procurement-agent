# Procurement Assistant Agent

An AI agent that helps business (B2B) buyers find suppliers, compare prices and draft
purchase orders. It combines a Neo4j knowledge graph, supplier policy documents (vector
search) and calculation tools, built with Google ADK on the Gemini API free tier.

- **Live demo:** https://procurement-agent-app.streamlit.app
- **Demo video (full walkthrough, about 9 minutes, 9:13):** https://drive.google.com/file/d/1oheyfuAHoa4XbK5HfsC_qsiizIIUbvrW/view?usp=drive_link
  The first 3 minutes show the main flow; the rest covers the evaluation and the limits.
- **Code:** https://github.com/Shreeyapanigrahi/procurement-agent

> **Sample data, not real companies.** Every supplier, product, price, rating,
> certification holding and policy document in this project is invented by
> `data/generate.py` (random seed 42). The supplier names are made-up words. Any
> resemblance to a real company is a coincidence; the names were not checked against any
> company register. Nothing here is real company or client data.

> **The live app runs on free tiers.** If it is slow or shows a "model busy" message, wait
> a minute and try again. The database pauses after 3 days without use and the app sleeps
> after 12 hours without visitors, so the first visit may need a wake-up. Each browser
> session can ask 10 questions.

## The problem

A buyer's question often looks like this: *"Which ISO 9001 certified packaging supplier
delivers to Chennai within 5 days, what are its payment terms, and what would 5,000 units
cost?"* The answer needs three kinds of information:

- **Structured facts:** who sells what, where they deliver and how fast, which
  certifications they hold, and the price tiers.
- **Policy text:** payment terms, returns, warranty and minimum order, written in each
  supplier's documents.
- **Arithmetic:** the tier price for the quantity, the total and the saving.

A chatbot that only searches documents cannot reliably filter by city, certification or
lead time, or work out a price. A database alone cannot read policy text. This project lets
an agent choose between graph queries, a filtered document search and a calculator. It
cites its sources and says "not found" when the data does not have the answer.

## Demo questions

The six questions from the live demo (`docs/SPEC.md` section 7). The expected answers come
from the generated sample data (`docs/PROGRESS.md`, Steps 2 and 5).

| # | Question | Shows | Answer in the sample data |
| --- | --- | --- | --- |
| 1 | Which suppliers in Pune sell corrugated boxes? | Graph lookup | Quillfern Packaging, Brindlemoor Cartons |
| 2 | Which ISO 9001 certified packaging suppliers deliver to Chennai within 5 days? | Multi-hop graph query | Quillfern Packaging, Sundarwick Pack Co, Oakhollis Containers |
| 3 | What are the return and payment terms of the cheapest one? | GraphRAG (graph, then documents) | Quillfern Packaging: Net 45, returns within 14 days |
| 4 | How much would 5,000 units of that product cost, and how much do I save? | Calculation tool | INR 74,800 against INR 93,500 at list price (saving INR 18,700) |
| 5 | Draft a purchase order for that, delivered to Chennai. | Multi-turn context + action | Draft PO, delivery to Chennai in 4 days, marked "DRAFT, not sent" |
| 6 | Which supplier offers free installation for drones? | Honest refusal | "The answer was not found in the data." |

## Architecture

```mermaid
flowchart TD
    U["Buyer in a browser"] --> UI["Streamlit chat UI<br/>app/streamlit_app.py"]
    UI --> A["Google ADK agent<br/>procurement_agent/agent.py"]
    A <--> G["Gemini API, free tier<br/>chooses tools, writes the answer"]
    A --> T["Five Python tools<br/>procurement_agent/tools.py"]
    T -->|"fixed, read-only Cypher"| N[("Neo4j AuraDB Free<br/>knowledge graph + vector index")]
    T -->|"embed the question"| E["Gemini embedding model"]
    S["Seed scripts, run once from a laptop<br/>data/generate.py, data/load_graph.py"] -->|"the only writer"| N
```

**Request flow**

1. The buyer asks a question in the Streamlit UI.
2. The ADK agent sends the question and the five tool descriptions to Gemini.
3. Gemini picks the tool or tools to call and their arguments.
4. Each tool runs a fixed, parameterised, read-only query on Neo4j (graph or vector
   index), or does a calculation.
5. Gemini writes the final answer from the tool results, ending with a "Sources:" line.
6. The UI shows the answer plus a **"How I answered"** panel listing each tool call, its
   inputs, its result and the sources.

**Knowledge graph** (525 nodes and 787 relationships after loading)

```mermaid
flowchart LR
    S(("Supplier")) -->|"SUPPLIES"| P(("Product"))
    P -->|"IN_CATEGORY"| C(("Category"))
    S -->|"LOCATED_IN"| CI(("City"))
    S -->|"DELIVERS_TO, leadDays"| CI
    S -->|"HOLDS"| CE(("Certification"))
    P -->|"HAS_TIER"| T(("PriceTier"))
    S -->|"HAS_DOC"| D(("DocChunk + embedding"))
```

The data has 30 suppliers, 120 products, 8 categories, 6 cities, 5 certifications, 266
price tiers and 90 document chunks from 30 policy documents. The vector index
`doc_chunk_embedding` uses 3,072 dimensions and cosine similarity.

**The five tools**

| Tool | What it does | Source |
| --- | --- | --- |
| `find_suppliers` | Filters by category or product keyword, head-office city, delivery city, maximum lead time, certification, maximum price and order quantity | Graph |
| `get_supplier_profile` | Products, certifications, cities served and rating of one supplier | Graph |
| `search_documents` | Top 4 policy chunks, searched only within the named suppliers' documents | Vector index, filtered through the graph |
| `calculate_bulk_price` | Tier price, total and saving against list price; flags orders below the minimum | Graph + `Decimal` arithmetic |
| `draft_purchase_order` | Checks the supplier sells the SKU, the minimum order and the delivery city, then drafts a PO marked "DRAFT, not sent" | Graph + calculation |

**Why a graph plus vectors (GraphRAG), not vector search alone.** The 30 policy documents
are similar in structure and differ mainly in their numbers. A search across *all*
suppliers for a generic question gave near-equal similarity scores (0.842 to 0.844) to
many suppliers, so vector search alone could not pick the right one. The agent therefore
narrows the suppliers through the graph first, then searches only their documents. Exact
filters ("ISO 9001", "within 5 days", "cheapest") are graph queries and are not guessed
from text. More detail: [`docs/interview-notes.md`](docs/interview-notes.md).

**Safety by design**

- The model never writes database queries. All Cypher is in `procurement_agent/queries.py`
  as named, parameterised strings, and the agent's tools only read. Only
  `data/load_graph.py` writes to Neo4j.
- Tools never crash the agent: errors come back as a readable `error` message.
- The agent's instruction says to answer only from tool results, to do arithmetic only
  through `calculate_bulk_price`, to end with a "Sources:" line, and to say "not found"
  with "Sources: none" when the data has no answer.
- The UI shows a friendly message for a Gemini rate limit (429), "model busy" (503) or an
  unreachable database, never a stack trace. A database check runs before each question,
  so a paused database costs no Gemini request.

## Run it yourself

**You need:** Python 3.11 or newer (built and tested on 3.13), a free Gemini API key from
Google AI Studio (do not link billing) and a free Neo4j AuraDB instance.

```bash
git clone https://github.com/Shreeyapanigrahi/procurement-agent.git
cd procurement-agent
python -m venv .venv
.venv\Scripts\activate            # Windows; on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the six variables. Never commit `.env`; it is
git-ignored.

| Variable | Used for |
| --- | --- |
| `GOOGLE_API_KEY` | Gemini API key (free tier) |
| `GEMINI_MODEL` | Chat model; this project used `gemini-3.5-flash-lite` |
| `GEMINI_EMBED_MODEL` | Embedding model; this project used `gemini-embedding-001` (the vector index expects 3,072 dimensions) |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` | AuraDB connection |

Then build the data and start the app. The comments give the Gemini requests each command
makes.

```bash
python scripts/check_connections.py   # tests Neo4j and Gemini (1 embedding request)
python data/generate.py               # sample CSVs + 30 policy documents (0 requests)
python data/load_graph.py             # dry run: checks the data, writes nothing (0 requests)
python data/load_graph.py --write     # loads graph + chunks + vector index (5 embedding requests; cached, so a re-run costs 0)
streamlit run app/streamlit_app.py    # chat UI
adk web                               # ADK developer UI (run from the repo root)
```

**Tests**

```bash
pytest tests/test_agent.py tests/test_chat.py tests/test_streamlit_app.py tests/test_eval.py   # offline: 0 API calls, no database
pytest                                                                                       # all tests: needs the loaded database and makes 2 embedding requests
```

**Evaluation**

```bash
python eval/score.py run1 run2          # re-score the saved answers (0 API calls)
python eval/run_eval.py run3 --dry-run  # shows the request budget of a new run (0 API calls)
```

A full new run used 58 to 65 model requests and 9 to 12 embedding requests in this
project, so check your free-tier daily limit first.

**Deploy (Streamlit Community Cloud).** Deploy `app/streamlit_app.py` from the `main`
branch with Python 3.13. Add the six variables in the app's Secrets field as top-level
lines (`NAME = "value"`, no `[section]` header); Streamlit turns them into environment
variables. Before a demo, resume the Aura database if it is paused, open the app so it
wakes up, and ask one question.

## Evaluation results

The agent was tested on **25 questions with known answers**: 6 simple graph lookups,
6 multi-hop graph questions, 5 document questions, 5 mixed (graph + documents +
calculation) and 3 unanswerable. The expected answers were computed from the generated CSV
files, independently of the agent's tools, and the set was frozen before the first run.
Run 1 was followed by four general fixes, then run 2 on the same frozen set. Model:
`gemini-3.5-flash-lite`. Scoring is a script check with no LLM judge, plus manual review
of failed or flagged answers.

| Metric | Target | Run 1 (before fixes) | Run 2 (after fixes) |
| --- | --- | --- | --- |
| Answer accuracy, strict | 20 of 25 | 21 of 25 (met) | 25 of 25 (met) |
| Answer accuracy, lenient | 20 of 25 | 21 of 25 (met) | 25 of 25 (met) |
| Tool choice (ADK trajectory, in order, arguments ignored) | 80% or better | 96% (met) | 96% (met) |
| Honest refusals | 3 of 3 | 1 of 3 (not met) | 3 of 3 (met) |
| Grounding, answerable questions | 100% | 19 of 22 (not met) | 22 of 22 (met) |
| Grounding, unanswerable ("Sources: none") | 100% | 2 of 3 (not met) | **2 of 3 (not met)** |
| Median response time, throttle waits subtracted | under 10 s | 6.1 s (met) | 8.1 s (met) |
| Median response time, raw | - | 11.2 s | 11.6 s |
| Gemini requests (model + embedding) | - | 58 + 9 | 65 + 12 |

"Strict" means every expected supplier is named and no other; "lenient" only requires the
expected ones. Tool choice over the 22 answerable questions alone was 95% in both runs.

**What the fixes were (between run 1 and run 2)**

1. Product keywords match word by word in any order ("5-ply box" finds "Corrugated Box
   5-Ply").
2. An empty `find_suppliers` result explains why it is empty and allows one retry with a
   category, when the user's words clearly mean a category.
3. A stronger instruction rule: an answer the data does not have must say "not found" and
   end with "Sources: none", even if a tool was called to check.
4. An instruction rule to put all sources on one "Sources:" line.

The specification (section 6) was updated to record these changes.

**What changed:** questions x1, m5, u2 and u3 went from fail to pass, and x2's grounding
went from fail to pass. Nothing newly failed. The median time got worse (6.1 s to 8.1 s).

**Remaining gaps**

- **u3 (grounding):** for "What is Quillfern Packaging's annual revenue?" the agent
  correctly says it was not found, but names the supplier profile it checked as its source
  instead of "Sources: none".
- **x1 (tool order):** the answer is right, but the agent called `calculate_bulk_price`
  before `search_documents`. The in-order check expects the reverse.

**Read these before quoting the numbers**

- **The questions were written against this data.** Claude Code (the AI coding assistant
  used to build this project) wrote the 25 questions after seeing the sample data and the
  tools. Scores are therefore likely optimistic compared with questions from real buyers.
  Three of them repeat demo questions 1, 2 and 6.
- **No held-out set.** The fixes were diagnosed on the same 25 questions they were then
  measured on, so run 2 overstates how well the fixes generalise. The fixes were kept
  general, and examples shown to the model are not from the eval set.
- **One run each.** LLM output varies between runs, and with 25 questions one question is
  4 percentage points. The m5 fix may also be partly run-to-run variation.
- **Single-turn only.** Follow-up questions ("that product") and `draft_purchase_order`
  are not in the evaluation. They were tested by hand in the UI.
- **Script check limits.** A right number attached to the wrong supplier could still pass,
  which is why failed and flagged answers were reviewed by hand.
- **Response time** subtracts the deliberate 5 s pause between Gemini requests (a
  free-tier safeguard). It still includes Gemini and Neo4j latency from one laptop.

Full reports, with every question and answer:
[`eval/results/report_run1.md`](eval/results/report_run1.md) and
[`eval/results/report_run1_vs_run2.md`](eval/results/report_run1_vs_run2.md).

## Known limitations

- **Sample data only.** The policy documents come from one template with different
  numbers, which is why a search over all suppliers' documents does not work well on its
  own (see above). Real documents would differ more.
- **Free tiers.** The chat model's free limits were 15 requests per minute and 500 per day
  (as shown in the Google AI Studio dashboard on 2026-12-15; not checked against Google's
  official docs). Gemini sometimes answers "model busy" (503). This was seen once on the
  live app, which recovered after a page refresh. The free tier may use prompts to improve
  Google's products, which is one more reason this project uses only made-up data.
- **Cold starts.** The AuraDB Free database pauses after 3 days unused and the app sleeps
  after 12 hours without visitors. How long a truly paused database takes to fail has not
  been measured.
- **The question limit** (10 per browser session) resets on a page refresh, so it limits
  honest use, not a determined user.
- **"That product" can be ambiguous.** When several suppliers are in the conversation, a
  follow-up like "5,000 units of that product" may be priced for more than one of them.
  Naming the supplier or SKU avoids this.
- **Document search returns the top 4 chunks overall,** not per supplier. When comparing
  several suppliers, one could in theory crowd out another. In the evaluation, every named
  supplier got at least one chunk.
- **Wrong database credentials and a paused database** show the same friendly message (the
  server log names the error type).
- **Purchase orders are drafts only.** Nothing is sent and no order is placed.

## Project structure

```
procurement_agent/   agent.py (ADK agent), tools.py (5 tools), queries.py (all Cypher),
                     db.py (Neo4j + embeddings), chat.py (UI backend)
app/                 streamlit_app.py (chat UI with "How I answered" panel)
data/                generate.py (sample data, seed 42), load_graph.py (graph + vectors),
                     templates/ (policy document template)
eval/                procurement.evalset.json (ADK eval set), build_evalset.py,
                     run_eval.py, score.py, results/ (saved answers and reports)
scripts/             check_connections.py
tests/               pytest tests (offline suites + database tests)
docs/                SPEC.md, PROGRESS.md, PROMPTS.md, demo-script.md, interview-notes.md
```

## How this was built

I set the goals and constraints (free tiers only, deployed on a public link, no real data),
chose the architecture (a knowledge graph plus graph-filtered document search) and
approved the evaluation design (an answer key computed independently from the data, no AI
judge). I directed the build step by step with Claude Code as my coding assistant. It wrote
most of the code; I reviewed every plan before a step started and every report after it.
I ran the demo questions myself in `adk web` and on the live app. The loader's own count
check caught the missing `LOCATED_IN` relationships, and I required a fix plus a guard
before moving on. When one evaluation target stayed unmet (grounding on unanswerable
questions, 2 of 3), I kept it in the report instead of hiding it. Decisions and open issues
are logged in [`docs/PROGRESS.md`](docs/PROGRESS.md).
