"""The five agent tools (SPEC section 6).

Rules these functions follow (CLAUDE.md):
- Every tool is READ-ONLY. Nothing here writes to Neo4j (`draft_purchase_order` only
  builds text).
- All Cypher lives in `queries.py`; values always travel as parameters.
- A tool never raises to the agent. Any problem is returned as a dict with an "error" key
  that the model can read and explain to the user.
- The docstrings are written for the model: they say when to use the tool, what each
  argument means and what comes back. The model does not see the code.

Money is INR. Prices are calculated with `Decimal` (exact decimal arithmetic) so totals
such as 5,000 x 14.96 are not spoiled by floating-point rounding.
"""

from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Optional

from neo4j.exceptions import DriverError, Neo4jError

from procurement_agent import db
from procurement_agent.queries import (
    COUNT_PRODUCTS_FOR_KEYWORD,
    FIND_SUPPLIERS,
    GET_PRODUCT_PRICING,
    GET_SUPPLIER_DELIVERY,
    GET_SUPPLIER_PROFILE,
    LIST_FILTER_VALUES,
    LIST_SUPPLIER_NAMES,
    SEARCH_CHUNKS,
    SEARCH_CHUNKS_FOR_SUPPLIERS,
    VECTOR_INDEX_NAME,
)

MAX_SUPPLIER_RESULTS = 10  # find_suppliers returns at most this many rows
DOCUMENT_TOP_K = 4  # search_documents returns this many chunks (SPEC section 6)
CURRENCY = "INR"


# ----------------------------------------------------------------------------- helpers


def _error(message: str, **extra: Any) -> dict:
    """Build the error dict that every tool returns instead of raising."""
    return {"error": message, **extra}


def _exception_error(exc: Exception) -> dict:
    """Turn an unexpected exception (database down, API limit) into a readable error dict."""
    text = str(exc)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return _error("The Gemini free-tier rate limit was reached. Ask the user to wait "
                      "about 10 seconds and try again.", rate_limited=True)
    if isinstance(exc, (DriverError, Neo4jError)):
        # `database_unavailable` lets the chat UI show its own fixed message (for example
        # when the free Aura instance is paused) without relying on the model's wording.
        return _error(f"The tool failed ({type(exc).__name__}). Tell the user the data "
                      "source is temporarily unavailable.", database_unavailable=True)
    return _error(f"The tool failed ({type(exc).__name__}). Tell the user the data source "
                  "is temporarily unavailable.")


def _clean(text: Optional[str]) -> Optional[str]:
    """Strip spaces; treat empty text as 'not given' (None) so the filter is switched off."""
    if text is None:
        return None
    text = text.strip()
    return text or None


def _is_whole_number(value: Any) -> bool:
    """True for an int (but not True/False, which Python also counts as ints)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _money(value: Any) -> Decimal:
    """Convert a database number to an exact Decimal (via text, so 14.96 stays 14.96)."""
    return Decimal(str(value))


def _to_float(amount: Decimal) -> float:
    """Round a Decimal to 2 places (paise) and return it as a plain number for the model."""
    return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _sorted_tiers(tiers: list[dict]) -> list[dict]:
    """Return price tiers as [{min_qty, unit_price}] sorted from the smallest quantity up."""
    return sorted(({"min_qty": t["min_qty"], "unit_price": t["unit_price"]} for t in tiers),
                  key=lambda t: t["min_qty"])


def _tier_for_quantity(tiers: list[dict], quantity: int) -> Optional[dict]:
    """Return the tier with the highest min_qty that is <= quantity, or None if none applies."""
    applicable = [t for t in _sorted_tiers(tiers) if t["min_qty"] <= quantity]
    return applicable[-1] if applicable else None


def _supplier_names() -> list[str]:
    """Return every supplier name in the graph, sorted."""
    return [row["name"] for row in db.run_query(LIST_SUPPLIER_NAMES)]


def _match_name(wanted: str, known: list[str]) -> Optional[str]:
    """Find `wanted` in `known`, ignoring case and outer spaces; return the stored spelling."""
    for name in known:
        if name.lower() == wanted.strip().lower():
            return name
    return None


def _supplier_not_found(name: str, known: list[str]) -> dict:
    """Error for an unknown supplier name; lists the real names so the model can correct it."""
    return _error(f"No supplier named '{name}'. Use one of the known supplier names, "
                  "or call find_suppliers to discover them.", known_suppliers=known)


def _quote(sku: str, quantity: int) -> dict:
    """Price `quantity` units of one SKU. Shared by calculate_bulk_price and the PO tool.

    Returns the pricing facts, or an error dict (unknown SKU, bad quantity, below minimum).
    """
    sku = (sku or "").strip()
    if not sku:
        return _error("sku is required, for example 'PKG-001'. Use find_suppliers to get SKUs.")
    if not _is_whole_number(quantity) or quantity < 1:
        return _error("quantity must be a whole number of units, 1 or more.")
    rows = db.run_query(GET_PRODUCT_PRICING, {"sku": sku.upper()})
    if not rows:
        return _error(f"No product with SKU '{sku}'. Use find_suppliers to look up valid SKUs.")
    row = rows[0]
    if quantity < row["min_order_qty"]:
        return _error(f"Quantity {quantity} is below the minimum order quantity of "
                      f"{row['min_order_qty']} units for {row['sku']} ({row['product']}).",
                      below_minimum=True, minimum_order_qty=row["min_order_qty"],
                      sku=row["sku"], supplier=row["supplier"])

    tier = _tier_for_quantity(row["tiers"], quantity)
    list_price = _money(row["list_price"])
    unit_price = _money(tier["unit_price"]) if tier else list_price
    total = unit_price * quantity
    list_total = list_price * quantity
    return {
        "sku": row["sku"],
        "product": row["product"],
        "supplier": row["supplier"],
        "quantity": quantity,
        "currency": CURRENCY,
        "list_price": _to_float(list_price),
        "tier_applied_from_qty": tier["min_qty"] if tier else None,
        "unit_price": _to_float(unit_price),
        "total": _to_float(total),
        "total_at_list_price": _to_float(list_total),
        "saving_vs_list_price": _to_float(list_total - total),
        "min_order_qty": row["min_order_qty"],
        "price_tiers": _sorted_tiers(row["tiers"]),
        "source": "graph: Product and PriceTier nodes",
    }


# ------------------------------------------------------------------------------- tools


def find_suppliers(
    category: Optional[str] = None,
    product_keyword: Optional[str] = None,
    located_in_city: Optional[str] = None,
    delivers_to_city: Optional[str] = None,
    max_lead_days: Optional[int] = None,
    certification: Optional[str] = None,
    max_unit_price: Optional[float] = None,
    min_qty: Optional[int] = None,
) -> dict:
    """Find suppliers (and the products they sell) that match the buyer's requirements.

    Use this first for questions like "which suppliers sell X", "who in Pune ...",
    "ISO 9001 suppliers that deliver to Chennai within 5 days". Give at least one of
    `category` or `product_keyword`. All filters are combined with AND; leave out any
    filter the user did not ask for. Results are sorted cheapest first (by unit price,
    then supplier name, then product name) and at most 10 rows are returned.

    Args:
        category: Exact category name, for example "Packaging" (case does not matter).
            Eight categories exist. If you pass an unknown one, the error lists the real ones.
        product_keyword: Words that must all appear in the product name, in any order
            (case does not matter): "5-ply box" finds "Corrugated Box 5-Ply".
            Use SINGULAR words: "corrugated box", not "corrugated boxes".
            For "which suppliers sell corrugated boxes" use product_keyword="corrugated box".
            For a whole kind of product (for example "stationery items") use
            `category` instead.
        located_in_city: City of the supplier's head office, for example "Pune". Use this
            for "suppliers in Pune" / "based in Pune".
        delivers_to_city: City the supplier must deliver to, for example "Chennai". Use this
            for "deliver to Chennai". Do not confuse it with located_in_city.
        max_lead_days: Longest acceptable delivery time in days. Requires delivers_to_city
            (lead time is stored per delivery city).
        certification: Certification the supplier holds: "ISO 9001", "ISO 14001", "BIS",
            "FSC" or "OHSAS 18001".
        max_unit_price: Highest acceptable unit price in INR (compared with the unit price
            returned in each row).
        min_qty: The quantity the buyer plans to order (despite the name, it is NOT a filter
            on the supplier's minimum order). When given, each row's `unit_price` is the bulk
            tier price at that quantity. When omitted, `unit_price` is the list price.

    Returns:
        A dict with `suppliers`: a list of rows, each with supplier, rating, sku, product,
        category, list_price, price_tiers (all bulk tiers), unit_price (price used for
        sorting; see `price_basis`), min_order_qty, meets_min_order (only if min_qty was
        given), and lead_days (only if delivers_to_city was given). A supplier can appear in
        several rows (one per matching product). Also `total_matches`, `truncated` (true if
        more than 10 rows matched) and `matching_suppliers` (every distinct supplier among
        ALL matches, so use it when the user asks "which suppliers"). To pick "the cheapest", use
        `unit_price` and compare like with like (the same product). If nothing matches,
        `suppliers` is empty and a `message` explains why and says whether one retry makes
        sense (for example with a category from `valid_categories`). On bad input the dict
        has `error`.
    """
    category = _clean(category)
    product_keyword = _clean(product_keyword)
    located_in_city = _clean(located_in_city)
    delivers_to_city = _clean(delivers_to_city)
    certification = _clean(certification)

    if category is None and product_keyword is None:
        return _error("Give at least one of category (for example 'Packaging') or "
                      "product_keyword (for example 'corrugated box').")
    if max_lead_days is not None:
        if not _is_whole_number(max_lead_days) or max_lead_days < 0:
            return _error("max_lead_days must be a whole number of days, 0 or more.")
        if delivers_to_city is None:
            return _error("max_lead_days needs delivers_to_city, because lead time is stored "
                          "per delivery city. Ask which city the goods go to.")
    if min_qty is not None and (not _is_whole_number(min_qty) or min_qty < 1):
        return _error("min_qty must be a whole number of units, 1 or more.")
    if max_unit_price is not None and max_unit_price < 0:
        return _error("max_unit_price must not be negative.")

    params = {
        "category": category, "product_keyword": product_keyword,
        "keyword_words": product_keyword.lower().split() if product_keyword else None,
        "located_in_city": located_in_city, "delivers_to_city": delivers_to_city,
        "max_lead_days": max_lead_days, "certification": certification,
        "max_unit_price": max_unit_price, "quantity": min_qty,
    }
    try:
        rows = db.run_query(FIND_SUPPLIERS, params)
        if not rows:
            return _empty_find_result(params)
    except Exception as exc:  # noqa: BLE001 - tools must never raise to the agent
        return _exception_error(exc)

    suppliers = []
    for row in rows[:MAX_SUPPLIER_RESULTS]:
        item = {
            "supplier": row["supplier"],
            "rating": row["rating"],
            "sku": row["sku"],
            "product": row["product"],
            "category": row["category"],
            "list_price": row["list_price"],
            "price_tiers": _sorted_tiers(row["tiers"]),
            "unit_price": row["unit_price_at_quantity"],
            "min_order_qty": row["min_order_qty"],
        }
        if min_qty is not None:
            item["meets_min_order"] = min_qty >= row["min_order_qty"]
        if delivers_to_city is not None:
            item["lead_days"] = row["lead_days"]
        suppliers.append(item)
    return {
        "currency": CURRENCY,
        "price_basis": (f"tier price at {min_qty} units" if min_qty is not None
                        else "list price (no quantity given)"),
        "total_matches": len(rows),
        "truncated": len(rows) > MAX_SUPPLIER_RESULTS,
        # Every distinct supplier among ALL matches (not cut at 10 rows), cheapest first.
        "matching_suppliers": list(dict.fromkeys(row["supplier"] for row in rows)),
        "suppliers": suppliers,
        "source": "graph: Supplier, Product, Category, City, Certification, PriceTier",
    }


def _empty_find_result(params: dict) -> dict:
    """Explain an empty find_suppliers result so the model knows whether to retry.

    Three cases, checked in this order:
    1. A filter value does not exist (for example an unknown city): name it and list the
       valid values.
    2. The keyword words match no product name at all: list the categories, because the
       user may have meant a kind of product ("stationery items"). One retry with
       `category` is allowed only if the user's words clearly mean one of them.
    3. Matching products exist, but no supplier meets all the other filters together: the
       honest answer is "not found"; the model must not drop a filter the user asked for.
    Changed in Step 8 after evaluation run 1, where the old fixed text ("Say the answer was
    not found") made the model give up after a keyword that was merely worded differently.
    """
    valid = db.run_query(LIST_FILTER_VALUES)[0]
    checks = [("category", params["category"], valid["categories"]),
              ("located_in_city", params["located_in_city"], valid["cities"]),
              ("delivers_to_city", params["delivers_to_city"], valid["cities"]),
              ("certification", params["certification"], valid["certifications"])]
    unknown = {name: {"given": value, "valid_values": options}
               for name, value, options in checks
               if value is not None and _match_name(value, options) is None}
    result: dict = {"suppliers": [], "total_matches": 0, "truncated": False,
                    "unknown_filter_values": unknown}
    if unknown:
        result["message"] = ("Some filter values do not exist in the data, so nothing "
                             "matched. Retry with a valid value if the user meant one of "
                             "them; otherwise say the answer was not found.")
        return result

    if params["keyword_words"]:
        count = db.run_query(COUNT_PRODUCTS_FOR_KEYWORD, {
            "category": params["category"], "keyword_words": params["keyword_words"]})
        if count[0]["products"] == 0:
            result["valid_categories"] = valid["categories"]
            result["message"] = (
                f"No product name contains all the words of product_keyword "
                f"'{params['product_keyword']}'. If the user's words clearly mean one of "
                "valid_categories (for example 'stationery items' means Stationery), "
                "retry ONCE with that category and without product_keyword, keeping the "
                "other filters. Otherwise say the answer was not found.")
            return result

    result["message"] = ("Matching products exist, but no supplier meets all of these "
                         "filters together. Say the answer was not found for these "
                         "requirements; do not drop a filter the user asked for.")
    return result


def get_supplier_profile(supplier_name: str) -> dict:
    """Get one supplier's profile: rating, certifications, cities, products and prices.

    Use this when the user asks about a specific supplier ("tell me about Quillfern
    Packaging", "what does X sell", "does X hold ISO 9001"). It does NOT contain payment,
    return or warranty terms; use search_documents for those.

    Args:
        supplier_name: The supplier's full name, for example "Quillfern Packaging"
            (case does not matter). Get names from find_suppliers if unsure.

    Returns:
        A dict with name, rating (1 to 5), founded_year, located_in (head-office city),
        certifications, delivers_to (list of {city, lead_days}) and products (list of
        {sku, name, category, list_price, min_order_qty, tiers}). If the supplier does not
        exist the dict has `error` and `known_suppliers`.
    """
    name = _clean(supplier_name)
    if name is None:
        return _error("supplier_name is required, for example 'Quillfern Packaging'.")
    try:
        rows = db.run_query(GET_SUPPLIER_PROFILE, {"supplier_name": name})
        if not rows:
            return _supplier_not_found(name, _supplier_names())
    except Exception as exc:  # noqa: BLE001
        return _exception_error(exc)

    profile = dict(rows[0])
    profile["located_in"] = profile["located_in"][0] if profile["located_in"] else None
    profile["certifications"] = sorted(profile["certifications"])
    profile["delivers_to"] = sorted(profile["delivers_to"], key=lambda d: d["city"])
    profile["products"] = sorted(
        ({**p, "tiers": _sorted_tiers(p["tiers"])} for p in profile["products"]),
        key=lambda p: p["sku"])
    profile["currency"] = CURRENCY
    profile["source"] = "graph: Supplier node and its relationships"
    return profile


def search_documents(question: str, supplier_names: Optional[list[str]] = None) -> dict:
    """Search the suppliers' policy documents for payment terms, returns, warranty,
    minimum order and delivery wording.

    Use this for questions about policies and terms ("return and payment terms of
    Quillfern Packaging"). Prefer to pass `supplier_names` (taken from an earlier
    find_suppliers result) so only those suppliers' documents are searched; without it,
    all 30 documents are searched and many suppliers score almost the same, so the result
    is weak. To compare several suppliers, call this ONCE with all their names in
    `supplier_names`. Each call returns the 4 best chunks overall and uses one embedding
    request of the free Gemini quota, so do not call it needlessly.

    Args:
        question: What to look for, in plain words, for example "return policy and
            payment terms".
        supplier_names: Optional list of full supplier names to restrict the search to.

    Returns:
        A dict with `chunks`: up to 4 items, best first, each with supplier, source (the
        document file name), text and score (0 to 1, higher is closer). Quote the numbers in
        `text` exactly. If the dict has `error`, report it; if `chunks` is empty, say the
        answer was not found.
    """
    question = _clean(question)
    if question is None:
        return _error("question is required, for example 'return policy and payment terms'.")
    try:
        chosen: list[str] = []
        if supplier_names:
            known = _supplier_names()
            unknown = [n for n in supplier_names if _match_name(n, known) is None]
            if unknown:
                return _supplier_not_found(", ".join(unknown), known)
            chosen = [_match_name(n, known) for n in supplier_names]  # stored spellings

        # Checks first, embedding last: bad input must not cost a Gemini request.
        vector = db.embed_text(question, task_type="RETRIEVAL_QUERY")
        if chosen:
            rows = db.run_query(SEARCH_CHUNKS_FOR_SUPPLIERS, {
                "suppliers": chosen, "embedding": vector, "top_k": DOCUMENT_TOP_K})
        else:
            rows = db.run_query(SEARCH_CHUNKS, {
                "index_name": VECTOR_INDEX_NAME, "top_k": DOCUMENT_TOP_K, "embedding": vector})
    except Exception as exc:  # noqa: BLE001
        return _exception_error(exc)

    chunks = [{"supplier": r["supplier"], "source": r["source"], "text": r["text"],
               "score": round(r["score"], 3)} for r in rows]
    result: dict = {"chunks": chunks, "searched": chosen or "all suppliers"}
    if not chunks:
        result["message"] = "No matching document text was found. Say the answer was not found."
    return result


def calculate_bulk_price(sku: str, quantity: int) -> dict:
    """Calculate the bulk price for a quantity of one product.

    Use this for "how much would N units cost" and "how much do I save". Do not do the
    arithmetic yourself; use the numbers returned here. The unit price is the bulk tier
    price for the quantity (highest tier whose minimum quantity is at most `quantity`); below
    the first tier the list price applies. Saving is measured against the list price.

    Args:
        sku: The product code, for example "PKG-001" (from find_suppliers).
        quantity: Number of units, a whole number of 1 or more.

    Returns:
        A dict with sku, product, supplier, quantity, currency (INR), list_price,
        unit_price, tier_applied_from_qty (null if the list price applies), total,
        total_at_list_price, saving_vs_list_price, min_order_qty and price_tiers.
        If the quantity is below the minimum order quantity, the dict has `error`,
        `below_minimum` = true and `minimum_order_qty`: tell the user the minimum.
        An unknown SKU also returns `error`.
    """
    try:
        return _quote(sku, quantity)
    except Exception as exc:  # noqa: BLE001
        return _exception_error(exc)


def draft_purchase_order(supplier_name: str, sku: str, quantity: int,
                         delivery_city: str) -> dict:
    """Draft a purchase order (PO) for one product. Nothing is sent or saved.

    Use this only when the user asks to draft or create a purchase order, after the
    supplier, product (SKU), quantity and delivery city are known from the conversation
    (for example "draft a PO for the cheapest one, delivered to Chennai"). If any of the
    four is missing, ask the user instead of guessing. The tool checks that the supplier
    sells the SKU, that the quantity meets the minimum order, and that the supplier
    delivers to the city.

    Args:
        supplier_name: Full supplier name, for example "Quillfern Packaging".
        sku: Product code, for example "PKG-001".
        quantity: Number of units, a whole number of 1 or more.
        delivery_city: City to deliver to, for example "Chennai".

    Returns:
        A dict with status "DRAFT, not sent", the order fields (supplier, sku, product,
        quantity, unit_price, total, saving_vs_list_price, delivery_city, lead_days) and
        `po_text`, the formatted draft to show the user as written. If a check fails
        the dict has `error` (and `minimum_order_qty` or `delivers_to` where relevant).
    """
    supplier = _clean(supplier_name)
    city = _clean(delivery_city)
    if supplier is None or city is None:
        return _error("supplier_name and delivery_city are both required.")
    try:
        quote = _quote(sku, quantity)
        if "error" in quote:
            return quote
        if quote["supplier"].lower() != supplier.lower():
            return _error(f"Supplier '{supplier}' does not sell {quote['sku']}; that product "
                          f"is sold by {quote['supplier']}.", sku=quote["sku"],
                          sold_by=quote["supplier"])
        delivery = db.run_query(GET_SUPPLIER_DELIVERY, {"supplier": quote["supplier"]})
    except Exception as exc:  # noqa: BLE001
        return _exception_error(exc)

    served = {row["city"].lower(): row for row in delivery}
    if city.lower() not in served:
        return _error(f"{quote['supplier']} does not deliver to '{city}'.",
                      delivers_to=sorted(row["city"] for row in delivery))
    stop = served[city.lower()]

    fields = {
        "status": "DRAFT, not sent",
        "supplier": quote["supplier"],
        "sku": quote["sku"],
        "product": quote["product"],
        "quantity": quote["quantity"],
        "currency": CURRENCY,
        "unit_price": quote["unit_price"],
        "total": quote["total"],
        "saving_vs_list_price": quote["saving_vs_list_price"],
        "delivery_city": stop["city"],
        "lead_days": stop["lead_days"],
    }
    fields["po_text"] = _format_po(fields, quote)
    fields["source"] = "graph: Product, PriceTier and DELIVERS_TO data"
    return fields


def _format_po(fields: dict, quote: dict) -> str:
    """Build the readable purchase-order text, clearly marked as a draft."""
    return "\n".join([
        "PURCHASE ORDER - DRAFT, not sent",
        "--------------------------------",
        f"Supplier:      {fields['supplier']}",
        f"Item:          {fields['product']} (SKU {fields['sku']})",
        f"Quantity:      {fields['quantity']:,} units",
        f"Unit price:    {CURRENCY} {fields['unit_price']:,.2f} "
        f"(list price {CURRENCY} {quote['list_price']:,.2f})",
        f"Total:         {CURRENCY} {fields['total']:,.2f}",
        f"Saving:        {CURRENCY} {fields['saving_vs_list_price']:,.2f} against list price",
        f"Deliver to:    {fields['delivery_city']}",
        f"Lead time:     {fields['lead_days']} days",
        "Buyer details: (to be added before sending)",
        "--------------------------------",
        "This is a draft for review. It has not been sent or saved anywhere.",
    ])
