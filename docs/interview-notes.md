# Interview notes

Honest answers to likely questions about this project. Every number comes from
`docs/PROGRESS.md` or `eval/results/`. Where an answer is reasoning rather than a
measurement, it says so.

## 1. Why GraphRAG instead of plain vector search?

**Short answer:** in this data, vector search alone could not tell the suppliers apart,
and several questions need exact filters and arithmetic that text search cannot do.

**The evidence.** After loading the 90 policy chunks, a search across all suppliers for a
generic question gave near-equal similarity scores, **0.842 to 0.844**, to many
suppliers. The 30 policy documents share one structure and differ mainly in their numbers
(days, percentages, payment terms), so their embeddings are close. Searching only
Quillfern Packaging's chunks, by contrast, returned its Returns chunk first (14 days).

**How the design uses that.** Each `DocChunk` node is linked to its supplier
(`(Supplier)-[:HAS_DOC]->(DocChunk)`). The agent first narrows the suppliers through the
graph (`find_suppliers`), then calls `search_documents` with those supplier names. The
query only scores chunks linked to those suppliers. The agent instruction tells the model
to pass `supplier_names`, because the unfiltered search is weak.

**The structural argument (reasoning, not measured).** "ISO 9001 certified", "delivers to
Chennai within 5 days" and "cheapest" are exact filters, joins and comparisons over
structured data. A graph query answers them exactly. A text search can only find text that
looks similar and leave the model to guess.

**Honest caveat.** The near-equal scores are partly a result of templated sample
documents. Real policy documents differ more, so plain vector search would do better on
them than here. The case for filtering by graph facts first still holds, but this project
did not measure it on real documents.

## 2. Why fixed queries instead of letting the model write Cypher?

- **Safety:** the tools only read. The model cannot write, delete or run an expensive query.
  Only `data/load_graph.py` writes to the database.
- **No injection:** every query is a named, parameterised string in
  `procurement_agent/queries.py`. User text is passed as a parameter, never pasted into
  the query.
- **Testable:** each tool has pytest tests against the loaded sample data, so a query's
  behaviour is fixed and checked.
- **Trade-off:** less flexible. A question the five tools do not cover cannot be answered
  (for example, annual revenue is not in the data, so the agent must say "not found").
  The next step would be text-to-Cypher with safeguards: a read-only database user, query
  validation, and limits on time and rows.

## 3. How does the agent avoid made-up answers?

- The instruction says to answer only from tool results, never from general knowledge.
- All arithmetic goes through `calculate_bulk_price` (exact `Decimal` maths), so the model
  does not do sums itself.
- Every answer ends with a "Sources:" line, and the UI's "How I answered" panel shows each
  tool call, its inputs and its result, so a reviewer can check the answer.
- When the data has no answer, the agent must say "not found" and end with "Sources: none".
- Empty tool results explain why they are empty (for example, a city that does not exist
  in the data), so the model has no reason to guess.

**How the evaluation checks it:** 3 unanswerable questions (honest refusals: 1 of 3 in
run 1, 3 of 3 in run 2), and a grounding check that every answer names a supplier or
document a tool really returned (22 of 22 answerable in run 2). Grounding on unanswerable
questions is still **2 of 3** (see section 6, u3).

## 4. What does the evaluation prove, and what does it not prove?

**Setup:** 25 questions (6 simple graph, 6 multi-hop, 5 document, 5 mixed,
3 unanswerable). The expected answers were computed from the CSV files independently of
the tools, and the set was frozen before run 1. Each question runs once in a fresh
session. Scoring is a script with no LLM judge, plus manual review of failed or flagged
answers. Tool choice uses ADK's `TrajectoryEvaluator` (in order, arguments ignored).

| Metric | Target | Run 1 | Run 2 |
| --- | --- | --- | --- |
| Accuracy, strict | 20 of 25 | 21 | 25 |
| Tool choice | 80% | 96% | 96% |
| Honest refusals | 3 of 3 | 1 | 3 |
| Grounding, answerable | 100% | 19 of 22 | 22 of 22 |
| Grounding, unanswerable | 100% | 2 of 3 | 2 of 3 (not met) |
| Median time, waits subtracted | under 10 s | 6.1 s | 8.1 s |

**What it shows:**

- On these 25 questions and this data, the agent picks suitable tools, gets the key facts
  and numbers right, and refuses when the data has no answer.
- The four fixes after run 1 resolved the specific failures (x1, m5, u2, u3 accuracy;
  x2 grounding), and nothing that passed in run 1 failed in run 2.
- The process can be repeated: frozen questions, an independent answer key, offline
  scoring (0 API calls) and a request count for every run (58 + 9 and 65 + 12 Gemini
  model + embedding requests).

**What it does not show:**

- **How it does on real buyers' questions.** Claude Code (the AI coding assistant I used)
  wrote the questions after seeing the data and the tools, so scores are likely optimistic.
- **That the fixes generalise.** They were diagnosed and measured on the same 25
  questions, with no held-out set.
- **Stability.** Each version ran once. LLM output varies, and one question is 4
  percentage points. The m5 fix may be partly run-to-run variation: in run 2 the model
  chose the right category on its first call, so the new retry hint was never used.
- **Multi-turn use.** Follow-ups and `draft_purchase_order` are not in the eval; they were
  only tested by hand in the UI.
- **Perfect accuracy.** "25 of 25" means 25 of these 25. A script check can pass a right
  number attached to the wrong supplier, which is why flagged answers were read by hand.
- **Response time in production.** The median subtracts the deliberate 5 s throttle and
  was measured from one laptop.

## 5. What went wrong in evaluation run 1, and what fixed it?

| Failure in run 1 | Cause | Fix |
| --- | --- | --- |
| x1 said "not found" on an answerable question | Keyword "3-ply corrugated box" in a different word order from the product name "Corrugated Box 3-Ply", and the empty result told the model to give up | Keywords match word by word in any order; an empty result says which of three cases applies |
| m5 said "not found" on an answerable question | The model passed "electrical" as a product keyword instead of the category | The empty result lists the valid categories and allows one retry with a category (in run 2 the model chose the category on its first call, so this hint was not used) |
| u2, u3 not counted as honest refusals | The answers said "no suppliers were found" and "not available" instead of "not found" | Stronger instruction: say "not found" and end with "Sources: none", even after calling a tool |
| x2 grounding failed (right answer) | The model wrote its sources as a multi-line list, which the check does not read | Instruction: all sources on one "Sources:" line |

All fixes were kept general, and the examples shown to the model are not from the eval set.

## 6. What went wrong along the way?

**The silent LOCATED_IN failure (Step 3).** The first real load created every node and
relationship except the 30 `LOCATED_IN` links. The query read `row.supplier`, but
`suppliers.csv` calls that column `name`. A missing key gives `null` in Cypher, and a match
on `null` finds nothing, so the load skipped those rows **without any error**. The count
table that `load_graph.py` prints (in Neo4j against expected) showed the gap. Fix: the
right column name, and every relationship step now stops with an error if any row fails to
match. A corrective run added only those 30, and a further run added 0. **Lesson:** a data
load can "succeed" and still be wrong, so always compare counts with what you expect.

**Gemini 503 "model busy".** Free-tier models are sometimes overloaded.

- *In the app:* `on_model_error_callback` turns a 429 (rate limit) or 503 into a friendly
  reply instead of a crash. Other errors are still raised so they are not hidden. The early
  plan said "retry after about 10 s", but the code does not retry: it shows the message and
  lets the user ask again. The 503 message was first tested offline only. It then appeared
  once on the live app (Step 9), and the app recovered after a page refresh.
- *In the evaluation:* a 503 counts as "not run", not as a wrong answer. The question is
  not saved, the run stops, and the same command resumes it. Run 2 was interrupted twice
  this way. Those attempts cost 7 model + 2 embedding requests, which are included in the
  reported total. The run resumed after waits of 4 and 6 minutes, with the cap lowered so
  the whole run stayed under 100 model requests.

**The u3 gap (still open).** For "What is Quillfern Packaging's annual revenue?" the agent
correctly says it was not found, but ends with "Sources: Quillfern Packaging; graph: ..."
instead of "Sources: none". The instruction already says "even if you called a tool to
check", so this is the model not following a rule. It was not fixed further because a fix
could not be verified the same day (2 full runs per day was the limit). A related detail:
the UI's `extract_sources` only reads the text on the same line as "Sources:".

**Also worth knowing:**

- A dead database address made one tool call hang for about 30 s per query (93 s in one
  test). Setting driver timeouts cut it to about 10 s, and the app now checks the database
  before sending a question to Gemini.
- "That product" is ambiguous when several suppliers are in the chat. In one live check
  the agent priced two products. The example buttons avoid it by naming the SKU.

## 7. What would you improve next?

1. **A held-out test set written by someone else,** and multi-turn questions including the
   purchase order, run several times to measure variance.
2. **Close the u3 gap in code, not only in the prompt:** when an answer says "not found",
   force the sources line to "Sources: none", and read sources across lines.
3. **Per-supplier document ranking** (still one embedding request): return the top chunks
   per named supplier, so one supplier cannot crowd out another.
4. **Text-to-Cypher with safeguards** for questions the five tools do not cover.
5. **Multi-agent routing and real data connectors** (SPEC section 13), with real, varied
   documents to test whether the GraphRAG advantage holds.
6. **Measure** how long a truly paused AuraDB instance takes to fail, which is still
   unverified.

## 8. How did you stay within the free tiers?

- A `before_model_callback` keeps 5 s between Gemini requests (at most 12 per minute,
  under the 15 per minute shown in the dashboard), and ADK's `max_llm_calls=8` caps each
  question.
- Embeddings are cached on disk, keyed by a hash of the text plus the model name, so
  reloading the 90 chunks costs 0 requests.
- Every evaluation run logs its request count and has a hard cap of 100 model requests.
- The app limits each browser session to 10 questions and checks the database before
  calling Gemini.

## 9. My role ("How much of this did you build yourself?")

> "I set the goals and constraints (free tiers only, deployed on a public link, no real
> data), chose the architecture (a knowledge graph plus graph-filtered document search) and
> approved the evaluation design (an answer key computed independently from the data, no
> AI judge). I directed the build step by step with Claude Code as my coding assistant. It
> wrote most of the code; I reviewed every plan before a step started and every report
> after it. I ran the demo questions myself in `adk web` and on the live app. The loader's
> own count check caught the missing LOCATED_IN relationships, and I required a fix plus a
> guard before moving on. When one evaluation target stayed unmet (grounding on
> unanswerable questions, 2 of 3), I kept it in the report instead of hiding it."

Be ready for the follow-up "explain this file": every decision and its reason is logged in
`docs/PROGRESS.md`.
