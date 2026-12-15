# Demo video script (3-minute short version)

**Recorded video:** a longer full walkthrough of about 9 minutes (9:13):
https://drive.google.com/file/d/1oheyfuAHoa4XbK5HfsC_qsiizIIUbvrW/view?usp=drive_link

This page is the short 3-minute version, for a quick live demo or a shorter cut. The
recorded video is the longer 9:13 walkthrough: its first 3 minutes show the main flow, and
the rest covers the evaluation and the limits.

Structure from `docs/SPEC.md` section 13: problem (30 s), live demo of questions 2 to 5
(2 min), evaluation results (30 s). Expected answers come from `docs/PROGRESS.md`
(Steps 2, 5 and 6), so you can check each one while recording.

## Before recording (the day before and 10 minutes before)

1. **Day before:** open the Aura console and resume the database if it is paused (it
   pauses after 3 days unused).
2. **10 minutes before:** open https://procurement-agent-app.streamlit.app so it wakes up
   (it sleeps after 12 hours without visitors). Ask one warm-up question, then click
   **New chat**.
3. Close other tabs and notifications. Zoom the browser so the text is readable in the
   video.
4. Type questions 2 to 5 **in one chat session** (do not use the example buttons): the
   follow-ups "the cheapest one", "that product" and "that" need the earlier turns.
5. Each session allows 10 questions. A full take uses 4, plus 1 warm-up. Click **New chat**
   before a second take.
6. Answers take several seconds, because the app keeps a deliberate 5 s pause between
   Gemini requests to stay within the free tier. Cut the waiting time in editing and add a
   small on-screen note "waiting time cut", so the video stays honest.

## Part 1: The problem (0:00 to 0:30)

*Screen: the app's start page, with the "About this demo" note visible.*

> "Business buyers ask questions like: which certified supplier can deliver to Chennai
> within five days, what are its payment terms, and what will five thousand units cost?
> The answer is spread across three places: catalogue facts like cities, certifications
> and price tiers; policy documents with payment and return terms; and arithmetic.
> I built an AI agent that combines a Neo4j knowledge graph, a document search and a
> calculator, and shows exactly how it got each answer. All the data is made up, and the
> whole thing runs on free tiers."

## Part 2: The demo, questions 2 to 5 (0:30 to 2:30, about 30 s each)

### Question 2: multi-hop graph query

Type: **Which ISO 9001 certified packaging suppliers deliver to Chennai within 5 days?**

- Expected: Quillfern Packaging, Sundarwick Pack Co, Oakhollis Containers.
- Open **How I answered**: point at `find_suppliers` and its inputs (the certification,
  the delivery city Chennai and the 5-day limit).

> "This is a multi-hop question: certification, category, delivery city and lead time.
> The agent doesn't guess. It calls a fixed, read-only graph query, and the panel shows
> the exact filters it used."

### Question 3: GraphRAG (graph, then documents)

Type: **What are the return and payment terms of the cheapest one?**

- Expected: Quillfern Packaging; payment Net 45; returns within 14 days.
- In the panel: point at `search_documents` and that it searched Quillfern Packaging's
  documents only. Point at the "Sources:" line.

> "'The cheapest one' refers back to the last answer. The graph picks the supplier, and
> only then does the agent search that supplier's policy documents. That's GraphRAG: the
> graph narrows the search, so the text found belongs to the right supplier."

### Question 4: calculation tool

Type: **How much would 5,000 units of that product cost, and how much do I save?**

- Expected: INR 74,800, against INR 93,500 at list price, a saving of INR 18,700.
- In the panel: point at `calculate_bulk_price` with the SKU (PKG-001) and quantity 5,000.

> "The model never does arithmetic itself. A calculator tool looks up the right price
> tier and computes the total and the saving with exact decimals."

**If it prices more than one product** (a known limit: "that product" can be ambiguous),
say so on camera or re-take with: *How much would 5,000 units of Quillfern Packaging's
corrugated box (PKG-001) cost, and how much do I save?*

### Question 5: multi-turn action

Type: **Draft a purchase order for that, delivered to Chennai.**

- Expected: a draft PO for Quillfern Packaging, PKG-001, 5,000 units, the same total as
  question 4, delivery to Chennai in 4 days, marked **"DRAFT, not sent"**.
- In the panel: point at `draft_purchase_order`.

> "It remembers the supplier, product and quantity from the conversation. Before
> drafting, it checks that the supplier sells this product, that the quantity meets the
> minimum order and that it delivers to Chennai. And it is only a draft: nothing is sent."

## Part 3: Evaluation results (2:30 to 3:00)

*Screen: the "Evaluation results" table in the README on GitHub.*

> "I tested the agent on 25 questions with known answers, including three it should
> refuse. The first run scored 21 out of 25 and refused honestly on only 1 of 3. I fixed
> the causes and re-ran the same set: 25 out of 25, 3 out of 3 refusals, and a median of
> about 8 seconds with the deliberate pauses taken out. One target is still not met: on
> one unanswerable question it cites a source instead of 'none'. To be fair about these
> numbers: the questions were written against this sample data, and the fixes were
> measured on the same set, so real buyers' questions would likely score lower. The live
> link and the full reports are in the repo."

## If something goes wrong while recording

| What you see | What to do |
| --- | --- |
| "Model busy" (503) or rate-limit (429) message | Wait 1 to 2 minutes, click **New chat**, start the take again. Seen once on the live app (Step 9); a refresh fixed it. |
| Database warning | Resume the database in the Aura console, wait until it shows Running, refresh the app. |
| The 10-question limit message, input disabled | Click **New chat** (or refresh the page). |
| A wrong or odd answer | Do not edit it out silently. Re-take, or keep it and say what happened: it is an honest demo. |
