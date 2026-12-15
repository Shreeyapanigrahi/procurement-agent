# Procurement Assistant Agent: specification

Version 1.0 · 15 December 2026 · Owner: Shreeya Panigrahi · Target: demo-ready by 3 January 2027

## 1. Summary

The Procurement Assistant is an AI agent that helps business (B2B) buyers find suppliers,
compare prices and draft purchase orders. It answers by combining a knowledge graph,
supplier documents and calculation tools. It is fully standalone: it does not depend on
any TypeScript or web project.

**Purpose:** prove AI competency to the client's AI project managers with a working demo,
not just trainings. It demonstrates:

- **Knowledge graphs and a semantic layer:** suppliers, products, prices and
  certifications modelled as a graph
- **GraphRAG:** answers that combine graph facts with text retrieved from supplier
  documents
- **Agentic AI:** an agent that chooses and calls tools to answer multi-step questions
- **Evaluation:** a test set with measured accuracy and before/after improvements
- **Deployment:** a live public link, built only on free tiers

**Deliverables:** live demo link, public GitHub repo, evaluation report, 3-minute demo
video.

## 2. Scope

**In scope**

- Generated sample data: suppliers, products, price tiers, cities, certifications,
  policy documents
- Knowledge graph in Neo4j, with document chunks linked to suppliers and a vector index
- One Google ADK agent using five tools (section 6)
- Streamlit chat UI showing the answer plus the tools and sources used
- Evaluation set of 25 questions with a scored report
- Deployment to a public URL

**Out of scope**

- Real company or client data
- Any TypeScript or MarketHub project
- Microsoft Copilot Studio (needs a paid license)
- Login, user accounts, saved chat history
- Sending emails or placing real orders
- Fine-tuning or training models

## 3. Fixed technical decisions

Do not change these without asking.

| Layer | Choice | Cost |
| --- | --- | --- |
| Language | Python 3.11 or newer | Free |
| Build assistant | Claude Code in VS Code | Personal Claude plan |
| Agent framework | Google ADK (`google-adk`) | Free, open source |
| Agent's LLM | A Gemini Flash model on the Gemini API free tier (check Google AI Studio for the current model name; set it in `GEMINI_MODEL`) | Free tier, no billing linked |
| Embeddings | Gemini embedding model, same API key (`GEMINI_EMBED_MODEL`) | Free tier |
| Graph + vector search | Neo4j AuraDB Free (graph and vector index in one database) | Free forever, no card |
| Graph driver | `neo4j` Python driver | Free |
| UI | Streamlit | Free, open source |
| Hosting | Streamlit Community Cloud | Free |
| Evaluation | ADK evaluation (`adk eval`) plus `eval/score.py` | Free |
| Tests | pytest | Free |
| Version control | Git + public GitHub repo | Free |

**Free-tier rules**

- The Gemini free tier may use prompts to improve Google's products, so use only made-up
  data.
- The free tier has per-minute and per-day request limits: cache during development and
  pause between evaluation questions.
- AuraDB Free pauses after 3 days without use. Resume it in the Aura console the day
  before any demo.

## 4. Architecture

Request flow:

1. The user asks a question in the **Streamlit UI**.
2. The **ADK agent** sends the question and the tool descriptions to **Gemini**.
3. Gemini decides which **tool(s)** to call and with what arguments.
4. Each tool runs a fixed, read-only query on **Neo4j AuraDB** (graph or vector index)
   or does a calculation.
5. The agent sends the tool results back to Gemini, which writes the final answer with
   sources.
6. The UI shows the answer and a "How I answered" panel with each tool call, its inputs
   and the sources.

A **seed script** runs once from the laptop to generate the data and load the database.

```
Streamlit UI  -->  ADK agent  <-->  Gemini API (free tier)
                       |
                       v
        find_suppliers / get_supplier_profile / search_documents
        calculate_bulk_price / draft_purchase_order
                       |
                       v
        Neo4j AuraDB Free (knowledge graph + vector index)
                       ^
                       |
        Seed script (generate.py + load_graph.py, run once)
```

## 5. Data and knowledge graph

A seed script generates a fixed sample dataset (random seed 42) and loads it into Neo4j.
The same seed always gives the same data, so evaluation results can be repeated.

### 5.1 Sample dataset

| Item | Count | Examples |
| --- | --- | --- |
| Suppliers | 30 | Rating 1–5, year founded |
| Products | 120 | Corrugated boxes, office chairs, LED panels |
| Categories | 8 | Packaging, office furniture, electrical, safety gear |
| Cities | 6 | Pune, Bengaluru, Hyderabad, Chennai, Delhi, Mumbai |
| Certifications | 5 | ISO 9001, ISO 14001, BIS, FSC, OHSAS 18001 |
| Price tiers | 2–3 per product | 100+, 1,000+, 5,000+ units |
| Policy documents | 30 (one per supplier) | Payment terms, returns, warranty, minimum order, delivery lead time |

**Data design rule:** the generator must deliberately include records that make every
demo question in section 7 answerable (questions 1 to 5), and must contain no drone
products, so question 6 is correctly unanswerable.

### 5.2 Graph schema: nodes

| Node | Key properties |
| --- | --- |
| `Supplier` | `name` (unique), `rating`, `foundedYear` |
| `Product` | `sku` (unique), `name`, `unitPrice` (INR), `minOrderQty` |
| `Category` | `name` (unique) |
| `City` | `name` (unique), `state` |
| `Certification` | `name` (unique) |
| `PriceTier` | `minQty`, `unitPrice` |
| `DocChunk` | `text`, `source`, `embedding` (vector) |

### 5.3 Graph schema: relationships

| Relationship | Meaning |
| --- | --- |
| `(Supplier)-[:SUPPLIES]->(Product)` | The supplier sells this product |
| `(Product)-[:IN_CATEGORY]->(Category)` | Product category |
| `(Supplier)-[:LOCATED_IN]->(City)` | Head office |
| `(Supplier)-[:DELIVERS_TO {leadDays}]->(City)` | Delivery coverage and lead time in days |
| `(Supplier)-[:HOLDS]->(Certification)` | Certifications held |
| `(Product)-[:HAS_TIER]->(PriceTier)` | Bulk price tiers |
| `(Supplier)-[:HAS_DOC]->(DocChunk)` | Chunks of the supplier's policy document |

**Why this is GraphRAG:** document chunks are nodes linked to their supplier. The agent
first narrows suppliers through the graph, then searches only those suppliers'
documents.

### 5.4 Loading steps

1. Generate CSV files and policy documents from templates (no LLM calls).
2. Create uniqueness constraints on `Supplier.name`, `Product.sku`, `Category.name`,
   `City.name`, `Certification.name`.
3. Load nodes and relationships with `MERGE` so the script can run twice without
   duplicates.
4. Split each policy document into chunks of about 500 characters, embed each chunk,
   store it as a `DocChunk` linked to its supplier. Pause between embedding calls.
5. Create a vector index on `DocChunk.embedding` (dimension = the embedding model's
   output size, cosine similarity).

## 6. Agent tools and behaviour

Each tool is a plain Python function with type hints and a clear docstring that the
model reads. Graph tools run fixed, parameterised Cypher queries; the model never writes
database queries itself.

| Tool | Inputs | Returns | Source |
| --- | --- | --- | --- |
| `find_suppliers` | At least one of `category` or `product_keyword`; optional `located_in_city`, `delivers_to_city`, `max_lead_days`, `certification`, `max_unit_price`, `min_qty` (see note below) | Matching suppliers with product, price at that quantity, delivery lead time | Graph |
| `get_supplier_profile` | `supplier_name` | Products, certifications, cities served, rating | Graph |
| `search_documents` | `question`; optional `supplier_names` | Top 4 matching chunks with supplier and source | Vector index, filtered by graph links |
| `calculate_bulk_price` | `sku`, `quantity` | Tier unit price, total, saving against base price | Graph |
| `draft_purchase_order` | `supplier_name`, `sku`, `quantity`, `delivery_city` | Formatted PO draft marked "DRAFT, not sent" | Graph + calculation |

**Note on `find_suppliers` (changed in Step 5, 2026-12-15, agreed with the user).** The
original inputs were `category` plus a single `city`. Two problems: demo question 1 asks for
"corrugated boxes", which is a product name inside the Packaging category, and `city` could
mean head office (Q1) or delivery city (Q2). So:

- `category` is an exact category name (case-insensitive); `product_keyword` is a separate
  optional case-insensitive "contains" match on the product name (singular keywords, for
  example "corrugated box"). At least one of the two is required.
- `located_in_city` = head-office city; `delivers_to_city` = a city the supplier delivers to.
- `max_lead_days` (new) needs `delivers_to_city`, because lead time is stored per delivery
  city; without it the tool returns a clear error.
- `min_qty` is the quantity the buyer plans to order: rows then show the tier price at that
  quantity (list price when omitted). It is not a filter on the supplier's minimum order.
- Results: at most 10 rows, sorted by unit price, then supplier, product and SKU, so repeated
  runs give identical output. Each row has list price and all tier prices (needed for
  "cheapest"). The result also has `total_matches`, `truncated` and `matching_suppliers`
  (all distinct suppliers, not cut at 10 rows).

**Changes after evaluation run 1 (Step 8, 2026-12-15, agreed with the user).** Run 1 showed
two questions failing because a keyword was worded differently from the product name, and
the empty-result message told the model to give up. So:

- `product_keyword` is split into words; every word must appear in the product name, in
  any order ("5-ply box" finds "Corrugated Box 5-Ply"). Still a case-insensitive "contains"
  match per word, still one parameterised query.
- An empty result now says which of three cases applies: (1) a filter value does not exist
  (named, with the valid values, as before); (2) the keyword words match no product at all:
  the result lists `valid_categories` and allows ONE retry with `category`, only if the
  user's words clearly mean a category; (3) matching products exist but the other filters
  exclude them: the answer is "not found" and no filter may be dropped. Case 2 and 3 are
  told apart by one extra read-only query (`COUNT_PRODUCTS_FOR_KEYWORD`), run only when the
  result is empty.
- Agent instruction (6.1, rules 3 and 4): sources go on ONE "Sources:" line, and an answer
  about information the tools do not have must contain "not found" and end with
  "Sources: none", even if a tool was called to check.

### 6.1 Agent behaviour (system instruction)

1. Answer only from tool results, never from general knowledge.
2. For multi-part questions, call tools in sequence (for example find suppliers, then
   search their documents, then calculate the price).
3. End every answer with its sources: suppliers and documents used.
4. If tools return nothing relevant, say the answer was not found instead of guessing.
5. Below the minimum order quantity, say so and give the minimum.
6. Keep context within one chat session so follow-ups like "draft a PO for the cheapest
   one" work.

### 6.2 UI requirements

- Chat box with 4 clickable example questions
- Each answer has an expandable "How I answered" panel: tools called, inputs, sources
- "New chat" button that clears the session
- "About this demo" note: sample data only, built on free tiers
- Friendly message instead of a crash when the free-tier rate limit is hit

## 7. Demo questions

These six questions are the live demo script. The sample data must make questions 1 to
5 answerable.

| # | Question | Shows | Expected tools |
| --- | --- | --- | --- |
| 1 | Which suppliers in Pune sell corrugated boxes? | Graph lookup | `find_suppliers` |
| 2 | Which ISO 9001 certified packaging suppliers deliver to Chennai within 5 days? | Multi-hop graph query | `find_suppliers` |
| 3 | What are the return and payment terms of the cheapest one? | GraphRAG | `find_suppliers` then `search_documents` |
| 4 | How much would 5,000 units of that product cost, and how much do I save? | Calculation tool | `calculate_bulk_price` |
| 5 | Draft a purchase order for that, delivered to Chennai. | Multi-turn context + action | `draft_purchase_order` |
| 6 | Which supplier offers free installation for drones? | Honest refusal | none or `find_suppliers`, then "not found" |

## 8. Evaluation

The agent is tested on 25 questions with known answers. Because the data is generated,
every correct answer can be checked against the database.

| Question type | Count | Example |
| --- | --- | --- |
| Simple graph lookup | 6 | Suppliers of a category in a city |
| Multi-hop graph | 6 | Certified suppliers delivering to a city within N days |
| Document questions | 5 | A supplier's warranty period |
| Mixed graph + documents + calculation | 5 | Cheapest certified supplier, its payment terms, price for 2,000 units |
| Unanswerable | 3 | Data that does not exist in the dataset |

| Metric | How measured | Target |
| --- | --- | --- |
| Answer accuracy | Key facts match the expected answer (script check + manual review) | 20 of 25 or better |
| Tool choice | Tools called match expected tools (ADK tool-trajectory score) | 80% or better |
| Honest refusals | "Not found" on all unanswerable questions | 3 of 3 |
| Grounding | Every answer lists at least one real source | 100% |
| Response time | Median seconds per answer | Under 10 s |

**Process:** store the test set as an ADK eval set, run it with pauses, record each
failure and its cause (wrong tool, wrong arguments, missing data, model mistake), fix the
top causes (docstrings, instruction, tool inputs), run again, and report both runs.

## 9. Non-functional requirements

| Area | Requirement |
| --- | --- |
| Cost | Free tiers only; no billing account linked to the Gemini project |
| Secrets | Keys and passwords only in `.env` (local) and Streamlit secrets; `.env.example` committed instead |
| Data safety | Only generated sample data |
| Database safety | The agent cannot write to the graph; tools run fixed read queries only |
| Reliability | Tool errors are caught and returned to the agent as text |
| Code quality | Type hints everywhere; each tool has a pytest test against the sample data |
| Reproducibility | Pinned `requirements.txt`; seed 42 gives identical data every run |
| Documentation | README with live link, architecture, setup, evaluation table, known limitations |

## 10. Project structure

```
procurement-agent/
├── CLAUDE.md                 # Claude Code instructions (loaded every session)
├── .claude/settings.json     # blocks Claude Code from reading secrets
├── procurement_agent/        # ADK agent package
│   ├── __init__.py
│   ├── agent.py              # root_agent: model, instruction, tools
│   ├── tools.py              # the five tool functions
│   ├── queries.py            # fixed Cypher queries
│   └── db.py                 # Neo4j driver + embedding helper
├── data/
│   ├── generate.py           # sample CSVs + policy documents
│   ├── load_graph.py         # constraints, nodes, chunks, vector index
│   └── templates/            # policy document templates
├── app/streamlit_app.py      # chat UI + "How I answered" panel
├── eval/
│   ├── procurement.evalset.json
│   └── score.py
├── scripts/check_connections.py
├── tests/                    # pytest tests for each tool
├── docs/
│   ├── SPEC.md               # this file
│   ├── PROMPTS.md            # build prompts
│   ├── PROGRESS.md           # progress log
│   └── architecture.png
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 11. Deployment

The app runs on Streamlit Community Cloud at a public `*.streamlit.app` link, connected
to the Neo4j AuraDB Free database and the Gemini API free tier.

1. Create an AuraDB Free instance; save the URI and password (shown once).
2. Run `generate.py` and `load_graph.py` from the laptop against the Aura instance.
3. Create a Gemini API key in Google AI Studio; do not link billing.
4. Push the repo to GitHub, sign in to Streamlit Community Cloud with GitHub, deploy
   `app/streamlit_app.py` with Python 3.13 (chosen under "Advanced settings"; it cannot be
   changed later without deleting and redeploying the app).
5. Add secrets in the app settings: `GOOGLE_API_KEY`, `GEMINI_MODEL`,
   `GEMINI_EMBED_MODEL`, `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, as top-level
   TOML lines (`NAME = "value"`, no `[section]` header), so Streamlit turns them into
   environment variables.
6. Run the six demo questions on the live link.

**Before any demo:** resume the Aura database if paused, then open the app once so it
is awake.

## 12. Acceptance checklist

- [ ] Seed script builds the graph from scratch; running twice creates no duplicates
- [ ] All five tools pass their tests
- [ ] All six demo questions work on the live link, including the follow-up purchase order
- [ ] "How I answered" panel shows tools, inputs and sources for every answer
- [ ] Evaluation report meets the targets, with before-and-after runs
- [ ] No secrets in the repo; no billing linked to the Gemini project
- [ ] README has live link, architecture, setup, evaluation table and known limitations

## 13. Demo pack and interview points

**Demo pack for the AI managers:** live link, GitHub repo, evaluation summary, 3-minute
video (problem 30 s, demo of questions 2 to 5 for 2 min, evaluation results 30 s). Then
ask for a 15-minute live demo slot.

**Interview talking points**

- Why a knowledge graph plus vector search beats plain vector RAG for this data
- How graph-filtered document search works (GraphRAG)
- Why tools use fixed queries instead of model-written Cypher
- How the agent avoids made-up answers, and how the evaluation proves it
- What failed in the first evaluation run and what fixed it
- What to add next: text-to-Cypher with safeguards, multi-agent routing, real data connectors
