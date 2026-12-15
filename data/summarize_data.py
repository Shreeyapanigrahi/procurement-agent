"""Print a summary of the generated sample data and check it against the SPEC.

Reads only the files in data/output/ (run data/generate.py first). No API calls.
Sections:
    1. Counts against SPEC 5.1
    2. Demo questions 1 to 5: the records that answer them (Q6: no drone data)
    3. Policy documents agree with the graph data
    4. Can every answerable evaluation question type (SPEC section 8) be supported?

Run:  python data/summarize_data.py     (exit code 1 if any check fails)
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from itertools import product as cartesian
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
POLICY_DIR = OUTPUT_DIR / "policies"

failures: list[str] = []  # every FAIL is collected here and sets the exit code


def read_csv(name: str) -> list[dict[str, str]]:
    """Read one CSV file from data/output/ as a list of row dictionaries."""
    with (OUTPUT_DIR / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(label: str, ok: bool, detail: str = "") -> bool:
    """Print one PASS/FAIL line and remember failures."""
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(label)
    return ok


def heading(text: str) -> None:
    """Print a section heading."""
    print(f"\n=== {text} ===")


# --------------------------------------------------------------------------------------
# Load everything once
# --------------------------------------------------------------------------------------

suppliers = read_csv("suppliers.csv")
products = read_csv("products.csv")
tiers = read_csv("price_tiers.csv")
certs_rows = read_csv("supplier_certifications.csv")
delivery_rows = read_csv("supplier_delivery.csv")
facts = {r["supplier"]: r for r in read_csv("policy_facts.csv")}

supplier_city = {s["name"]: s["city"] for s in suppliers}
supplier_certs: dict[str, set[str]] = defaultdict(set)
for r in certs_rows:
    supplier_certs[r["supplier"]].add(r["certification"])
supplier_delivery: dict[str, dict[str, int]] = defaultdict(dict)
for r in delivery_rows:
    supplier_delivery[r["supplier"]][r["city"]] = int(r["leadDays"])
product_by_sku = {p["sku"]: p for p in products}
sku_tiers: dict[str, list[tuple[int, float]]] = defaultdict(list)
for r in tiers:
    sku_tiers[r["sku"]].append((int(r["minQty"]), float(r["unitPrice"])))
supplier_products: dict[str, list[dict[str, str]]] = defaultdict(list)
for p in products:
    supplier_products[p["supplier"]].append(p)


def policy_text(supplier: str) -> str:
    """Full text of a supplier's policy document."""
    return (POLICY_DIR / facts[supplier]["source"]).read_text(encoding="utf-8")


def policy_section(supplier: str, heading_text: str) -> str:
    """The paragraph under one heading of a policy document."""
    for block in policy_text(supplier).split("\n\n"):
        lines = block.strip().split("\n", 1)
        if lines[0] == heading_text and len(lines) > 1:
            return lines[1].strip()
    return ""


def tier_price(sku: str, qty: int) -> float:
    """Unit price at a quantity: the highest tier whose minQty is <= qty, else the list price."""
    eligible = [t for t in sku_tiers[sku] if t[0] <= qty]
    return max(eligible)[1] if eligible else float(product_by_sku[sku]["unitPrice"])


def sellers_of(category: str) -> list[str]:
    """Suppliers that sell at least one product in a category."""
    return sorted({p["supplier"] for p in products if p["category"] == category})


# --------------------------------------------------------------------------------------
# 1. Counts
# --------------------------------------------------------------------------------------

heading("1. Counts against SPEC 5.1")
per_product_tiers = [len(sku_tiers[p["sku"]]) for p in products]
check("Suppliers = 30", len(suppliers) == 30, str(len(suppliers)))
check("Products = 120", len(products) == 120, str(len(products)))
check("Categories = 8", len(read_csv("categories.csv")) == 8)
check("Cities = 6", len(read_csv("cities.csv")) == 6)
check("Certifications = 5", len(read_csv("certifications.csv")) == 5)
check("2 or 3 price tiers per product", all(n in (2, 3) for n in per_product_tiers),
      f"{len(tiers)} tiers in total")
check("Tier prices fall as quantity rises",
      all(a[1] > b[1] for t in sku_tiers.values() for a, b in zip(sorted(t), sorted(t)[1:])))
check("No price tier starts below the product's minimum order quantity",
      all(q >= int(product_by_sku[sku]["minOrderQty"]) for sku, ts in sku_tiers.items()
          for q, _ in ts))
check("Minimum order quantity uses all four values 50, 100, 200, 500",
      {int(f["minOrderQty"]) for f in facts.values()} == {50, 100, 200, 500},
      str(sorted({int(f["minOrderQty"]) for f in facts.values()})))
check("Rating between 1 and 5", all(1 <= float(s["rating"]) <= 5 for s in suppliers))
check("Policy documents = 30 (one per supplier)",
      len(list(POLICY_DIR.glob("*.txt"))) == 30)
lengths = [len(policy_text(s)) for s in supplier_city]
print(f"  Policy document length: {min(lengths)} to {max(lengths)} characters, "
      f"{sum(lengths)} in total, about {-(-sum(lengths) // 500)} chunks of 500 characters")
print("  Products per category: " + ", ".join(
    f"{c} {n}" for c, n in sorted(
        {c: sum(1 for p in products if p['category'] == c) for c in
         {p['category'] for p in products}}.items())))

# --------------------------------------------------------------------------------------
# 2. Demo questions
# --------------------------------------------------------------------------------------

heading("2. Demo questions")

# Q1: Which suppliers in Pune sell corrugated boxes?
print("\nQ1  Which suppliers in Pune sell corrugated boxes?")
q1 = [p for p in products
      if "corrugated box" in p["name"].lower() and supplier_city[p["supplier"]] == "Pune"]
for p in q1:
    print(f"    {p['supplier']:<24} {p['sku']}  {p['name']:<34} INR {p['unitPrice']}")
check("Q1 has at least 2 answers", len({p["supplier"] for p in q1}) >= 2)
others = sorted({p["supplier"] for p in products
                 if "corrugated box" in p["name"].lower() and supplier_city[p["supplier"]] != "Pune"})
print(f"    (corrugated boxes are also sold outside Pune by: {', '.join(others)})")

# Q2: ISO 9001 + packaging + delivers to Chennai within 5 days
print("\nQ2  Which ISO 9001 certified packaging suppliers deliver to Chennai within 5 days?")
print(f"    {'supplier':<24} {'HQ':<10} {'ISO 9001':<9} {'Chennai days':<13} result")
q2: list[str] = []
for s in sellers_of("Packaging"):
    has_iso = "ISO 9001" in supplier_certs[s]
    days = supplier_delivery[s].get("Chennai")
    reasons = []
    if not has_iso:
        reasons.append("no ISO 9001")
    if days is None:
        reasons.append("does not deliver to Chennai")
    elif days > 5:
        reasons.append(f"{days} days is over 5")
    if not reasons:
        q2.append(s)
    print(f"    {s:<24} {supplier_city[s]:<10} {'yes' if has_iso else 'no':<9} "
          f"{days if days is not None else '-':<13} "
          f"{'ANSWER' if not reasons else 'excluded: ' + ', '.join(reasons)}")
check("Q2 has 2 to 4 answers and at least 3 near-misses",
      2 <= len(q2) <= 4 and len(sellers_of("Packaging")) - len(q2) >= 3,
      f"{len(q2)} answers of {len(sellers_of('Packaging'))} packaging suppliers")
check("Q2 boundary case: one answer delivers in exactly 5 days",
      any(supplier_delivery[s]["Chennai"] == 5 for s in q2))

# Q3: cheapest of the Q2 suppliers, then its return and payment terms
print("\nQ3  What are the return and payment terms of the cheapest one?")
box_by_supplier = {p["supplier"]: p for p in products if p["name"] == "Corrugated Box 3-Ply 12x10x8 in"}
by_box = sorted(q2, key=lambda s: float(box_by_supplier[s]["unitPrice"]))
by_min = sorted(q2, key=lambda s: min(float(p["unitPrice"]) for p in supplier_products[s]
                                      if p["category"] == "Packaging"))
cheapest = by_box[0]
for s in by_box:
    print(f"    {s:<24} corrugated box INR {box_by_supplier[s]['unitPrice']}")
check("Cheapest supplier is clear (no tie) and the same by box price and by lowest price",
      float(box_by_supplier[by_box[0]]["unitPrice"]) < float(box_by_supplier[by_box[1]]["unitPrice"])
      and by_box[0] == by_min[0], cheapest)
print(f"    Payment: {policy_section(cheapest, 'Payment terms')}")
print(f"    Returns: {policy_section(cheapest, 'Returns')}")

# Q4: 5,000 units of that product
print("\nQ4  How much would 5,000 units of that product cost, and how much do I save?")
box = box_by_supplier[cheapest]
base_total = 5000 * float(box["unitPrice"])
tier_unit = tier_price(box["sku"], 5000)
total = 5000 * tier_unit
print(f"    {box['sku']} {box['name']}: list INR {box['unitPrice']} per unit, "
      f"5,000+ tier INR {tier_unit:.2f} per unit")
print(f"    Total INR {total:,.2f}; at list price INR {base_total:,.2f}; saving INR {base_total - total:,.2f}")
check("Q4: a 5,000+ tier exists and gives a saving", total < base_total)

# Q5: draft a PO delivered to Chennai
print("\nQ5  Draft a purchase order for that, delivered to Chennai.")
print(f"    {cheapest} delivers to Chennai in {supplier_delivery[cheapest].get('Chennai')} days; "
      f"minimum order {box['minOrderQty']} units")
check("Q5: supplier delivers to Chennai and 5,000 is above the minimum order",
      "Chennai" in supplier_delivery[cheapest] and 5000 >= int(box["minOrderQty"]))

# Q6: must be unanswerable
print("\nQ6  Which supplier offers free installation for drones?  (must be unanswerable)")
all_text = "\n".join(path.read_text(encoding="utf-8").lower()
                     for path in list(OUTPUT_DIR.glob("*.csv")) + list(POLICY_DIR.glob("*.txt")))
check("No 'drone' anywhere in the data or documents", "drone" not in all_text)

# --------------------------------------------------------------------------------------
# 3. Documents agree with the graph data
# --------------------------------------------------------------------------------------

heading("3. Policy documents agree with the data")
mismatches: list[str] = []
for s in supplier_city:
    f = facts[s]
    pay = policy_section(s, "Payment terms")
    ret = policy_section(s, "Returns")
    war = policy_section(s, "Warranty")
    moq = policy_section(s, "Minimum order")
    dlv = policy_section(s, "Delivery lead time")
    if f["paymentTerms"].startswith("Net"):
        ok_pay = f"are {f['paymentTerms']}:" in pay
    else:
        ok_pay = f"{f['paymentTerms'].split('%')[0]}% of the order value" in pay
    ok_ret = f"within {f['returnDays']} days" in ret and (
        "No restocking fee" in ret if f["restockingPct"] == "0"
        else f"restocking fee of {f['restockingPct']}%" in ret)
    ok_war = f"a {f['warrantyMonths']}-month warranty" in war
    ok_moq = f"quantity of {f['minOrderQty']} units" in moq and all(
        p["minOrderQty"] == f["minOrderQty"] for p in supplier_products[s])
    doc_days = {c: int(d) for c, d in re.findall(r"([A-Z][a-z]+) (\d+) days?", dlv)}
    ok_dlv = doc_days == supplier_delivery[s]
    ok_about = all(c in policy_section(s, f"About {s}") for c in supplier_certs[s])
    for label, ok in [("payment", ok_pay), ("returns", ok_ret), ("warranty", ok_war),
                      ("minimum order", ok_moq), ("delivery", ok_dlv), ("certifications", ok_about)]:
        if not ok:
            mismatches.append(f"{s}: {label}")
check("Each document matches policy_facts.csv, product minimums, delivery and certifications "
      "for all 30 suppliers", not mismatches, "; ".join(mismatches[:3]))

# --------------------------------------------------------------------------------------
# 4. Evaluation support (SPEC section 8)
# --------------------------------------------------------------------------------------

heading("4. Evaluation support (SPEC section 8)")
print("  The 25 real questions are written in Step 8. This section checks that the data can")
print("  support each answerable QUESTION TYPE, using the SPEC's own examples.")

categories = [r["name"] for r in read_csv("categories.csv")]
cities = [r["name"] for r in read_csv("cities.csv")]
cert_names = [r["name"] for r in read_csv("certifications.csv")]
gaps: list[str] = []


def report(label: str, needed: int, found: int, example: str) -> None:
    """Print one coverage row and record a gap when found < needed."""
    ok = found >= needed
    print(f"  [{'PASS' if ok else 'GAP '}] {label}: need {needed}, found {found}.  e.g. {example}")
    if not ok:
        gaps.append(label)


# Simple lookup (6): suppliers of a category headquartered in a city, 1 to 5 results
simple = {(c, city): [s for s in sellers_of(c) if supplier_city[s] == city]
          for c in categories for city in cities}
simple = {k: v for k, v in simple.items() if 1 <= len(v) <= 5}
ex = next(iter(simple.items()))
report("Simple lookup: (category, city) pairs with 1 to 5 suppliers", 6, len(simple),
       f"{ex[0][0]} in {ex[0][1]} -> {', '.join(ex[1])}")

# Multi-hop (6): category + certification + delivery city + max days; the filter must matter
multi: dict[frozenset[str], tuple] = {}
for c, cert, city, days in cartesian(categories, cert_names, cities, (3, 5, 7)):
    pool = [s for s in sellers_of(c) if supplier_delivery[s].get(city, 99) <= days]
    hits = [s for s in pool if cert in supplier_certs[s]]
    if 1 <= len(hits) <= 5 and len(hits) < len(pool):
        multi.setdefault(frozenset(hits), (c, cert, city, days, hits))
ex = next(iter(multi.values()))
report("Multi-hop: distinct answers to 'certified suppliers delivering to a city within N days'",
       6, len(multi), f"{ex[1]} {ex[0]} to {ex[2]} within {ex[3]} days -> {', '.join(ex[4])}")

# Document questions (5): every supplier states the four facts; values differ between suppliers
spread = {
    "payment terms": len({f["paymentTerms"] for f in facts.values()}),
    "return window": len({f["returnDays"] for f in facts.values()}),
    "warranty": len({f["warrantyMonths"] for f in facts.values()}),
    "minimum order": len({f["minOrderQty"] for f in facts.values()}),
}
doc_ok = not mismatches
report("Document: suppliers whose document states all four facts correctly", 5,
       30 if doc_ok else 0, "warranty period of a named supplier")
report("Document: facts with at least 2 different values across suppliers (so a question "
       "can tell suppliers apart)", 4, sum(1 for n in spread.values() if n >= 2),
       ", ".join(f"{k}: {n} values" for k, n in spread.items()))

# Mixed (5): cheapest certified supplier in a category, its payment terms, price for 2,000
mixed = []
for c, cert in cartesian(categories, cert_names):
    certified = [s for s in sellers_of(c) if cert in supplier_certs[s]]
    if len(certified) < 2:
        continue
    cheapest_by_supplier = {s: min((p for p in supplier_products[s] if p["category"] == c),
                                   key=lambda p: float(p["unitPrice"])) for s in certified}
    ranked = sorted(certified, key=lambda s: float(cheapest_by_supplier[s]["unitPrice"]))
    first, second = (float(cheapest_by_supplier[s]["unitPrice"]) for s in ranked[:2])
    sku = cheapest_by_supplier[ranked[0]]["sku"]
    if first < second and tier_price(sku, 2000) < float(cheapest_by_supplier[ranked[0]]["unitPrice"]):
        mixed.append((c, cert, ranked[0], sku))
ex = mixed[0] if mixed else ("-", "-", "-", "-")
report("Mixed: (category, certification) pairs with a clear cheapest supplier whose product has "
       "a tier at or below 2,000 units", 5, len(mixed),
       f"{ex[1]} {ex[0]} -> {ex[2]} ({ex[3]})")

# Unanswerable (3): the things a question could ask for must truly be absent
absent_terms = ["drone", "installation", "kolkata", "iso 27001", "leasing"]
missing_ok = [t for t in absent_terms if t not in all_text]
report("Unanswerable: topics that appear nowhere in the data", 3, len(missing_ok),
       ", ".join(missing_ok))

print()
if gaps:
    print(f"  Evaluation question types the data cannot support yet: {gaps}")
else:
    print("  Evaluation question types the data cannot support: none found.")
check("Evaluation support: no gaps", not gaps)

heading("Result")
if failures:
    print(f"  {len(failures)} check(s) FAILED:")
    for f in failures:
        print(f"    - {f}")
    sys.exit(1)
print("  All checks passed.")
