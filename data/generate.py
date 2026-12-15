"""Generate the sample procurement dataset (SPEC section 5.1).

Everything here is invented. No API or LLM calls are made. The random generator is
seeded with 42, so every run writes identical files.

Outputs go to data/output/ (git-ignored):
    categories.csv, cities.csv, certifications.csv, suppliers.csv, products.csv,
    price_tiers.csv, supplier_certifications.csv, supplier_delivery.csv,
    policy_facts.csv (answer key for the evaluation, not loaded into the graph),
    policies/<supplier>.txt (one policy document per supplier).

Run:  python data/generate.py
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
POLICY_DIR = OUTPUT_DIR / "policies"
TEMPLATE_PATH = ROOT / "templates" / "policy_template.txt"

# --------------------------------------------------------------------------------------
# Fixed reference data
# --------------------------------------------------------------------------------------

CITIES: dict[str, str] = {  # city -> state
    "Pune": "Maharashtra",
    "Bengaluru": "Karnataka",
    "Hyderabad": "Telangana",
    "Chennai": "Tamil Nadu",
    "Delhi": "Delhi",
    "Mumbai": "Maharashtra",
}

CERTIFICATIONS = ["ISO 9001", "ISO 14001", "BIS", "FSC", "OHSAS 18001"]

# Which categories may hold which certification (so the data looks believable).
ALL_CATEGORIES = [
    "Packaging", "Office Furniture", "Electrical", "Safety Gear",
    "Stationery", "Cleaning Supplies", "Industrial Tools", "Pantry Supplies",
]
CERT_AFFINITY: dict[str, list[str]] = {
    "ISO 9001": ALL_CATEGORIES,
    "ISO 14001": ALL_CATEGORIES,
    "BIS": ["Office Furniture", "Electrical", "Safety Gear", "Industrial Tools"],
    "FSC": ["Packaging", "Stationery"],
    "OHSAS 18001": ["Electrical", "Safety Gear", "Industrial Tools"],
}

SKU_PREFIX = {
    "Packaging": "PKG", "Office Furniture": "FUR", "Electrical": "ELE",
    "Safety Gear": "SAF", "Stationery": "STA", "Cleaning Supplies": "CLN",
    "Industrial Tools": "TLS", "Pantry Supplies": "PAN",
}

# Product types with a list price in INR. Eight per category. No drone products.
CATALOG: dict[str, list[tuple[str, float]]] = {
    "Packaging": [
        ("Corrugated Box 3-Ply 12x10x8 in", 22.00),
        ("Corrugated Box 5-Ply 18x14x12 in", 48.00),
        ("Stretch Film Roll 500 mm", 310.00),
        ("Bubble Wrap Roll 1 m x 50 m", 420.00),
        ("BOPP Packing Tape 48 mm x 100 m", 38.00),
        ("Paper Void Fill Roll 500 m", 260.00),
        ("Kraft Paper Mailer Bag 10x14 in", 9.50),
        ("Foam Edge Protector 1 m", 14.00),
    ],
    "Office Furniture": [
        ("Ergonomic Office Chair", 3200.00),
        ("Mesh Back Task Chair", 2400.00),
        ("Executive Desk 1.5 m", 7800.00),
        ("Workstation Desk 1.2 m", 4500.00),
        ("Filing Cabinet 4-Drawer", 6200.00),
        ("Bookshelf 5-Shelf", 3900.00),
        ("Visitor Chair", 1600.00),
        ("Conference Table 8-Seat", 21000.00),
    ],
    "Electrical": [
        ("LED Panel Light 600x600 mm 36 W", 780.00),
        ("LED Batten 20 W", 260.00),
        ("Extension Board 6-Socket", 340.00),
        ("Copper Wire 1.5 sq mm 90 m Coil", 1350.00),
        ("MCB 32 A Single Pole", 210.00),
        ("Ceiling Fan 1200 mm", 1650.00),
        ("Cable Tie Pack 100 pcs", 45.00),
        ("Power Strip with Surge Guard", 520.00),
    ],
    "Safety Gear": [
        ("Safety Helmet", 180.00),
        ("Cut-Resistant Safety Gloves", 120.00),
        ("Steel Toe Safety Shoes", 950.00),
        ("High-Visibility Vest", 140.00),
        ("Safety Goggles", 85.00),
        ("Ear Plugs Box 50 Pairs", 260.00),
        ("N95 Dust Mask Box 20 pcs", 380.00),
        ("Workplace First Aid Kit", 680.00),
    ],
    "Stationery": [
        ("A4 Copier Paper 500 Sheets", 240.00),
        ("Ball Pen Box 50 pcs", 250.00),
        ("Spiral Notebook A5", 60.00),
        ("Heavy Duty Stapler", 320.00),
        ("Whiteboard Marker Box 10 pcs", 210.00),
        ("File Folder Pack 25 pcs", 280.00),
        ("Sticky Notes Pack 12 Pads", 190.00),
        ("Black Toner Cartridge", 2600.00),
    ],
    "Cleaning Supplies": [
        ("Floor Cleaner 5 L", 380.00),
        ("Hand Sanitiser 5 L", 650.00),
        ("Microfibre Cloth Pack 10 pcs", 260.00),
        ("Toilet Cleaner 1 L", 120.00),
        ("Mop with Bucket", 890.00),
        ("Garbage Bags 60 L Pack 30", 160.00),
        ("Dustbin 40 L", 450.00),
        ("Glass Cleaner 5 L", 340.00),
    ],
    "Industrial Tools": [
        ("Cordless Drill 12 V", 3400.00),
        ("Spanner Set 12 pcs", 1150.00),
        ("Hammer 1 kg", 380.00),
        ("Measuring Tape 5 m", 160.00),
        ("Digital Vernier Caliper", 1250.00),
        ("Hand Saw 18 in", 420.00),
        ("Screwdriver Set 32 pcs", 780.00),
        ("Bench Vice 4 in", 1900.00),
    ],
    "Pantry Supplies": [
        ("Paper Cups 150 ml Pack 100", 110.00),
        ("Tea Bags Box 100", 220.00),
        ("Instant Coffee 500 g", 640.00),
        ("Sugar Sachets Box 500", 190.00),
        ("Drinking Water Can 20 L", 90.00),
        ("Electric Kettle 1.5 L", 890.00),
        ("Disposable Plates Pack 100", 150.00),
        ("Assorted Biscuits Carton", 480.00),
    ],
}

BOX = "Corrugated Box 3-Ply 12x10x8 in"  # the product behind demo questions 1, 4 and 5
ITEM_INFO = {name: (cat, price) for cat, items in CATALOG.items() for name, price in items}

# Minimum order quantity per supplier (units per product). Quillfern is pinned to 100.
MIN_ORDER_VALUES = [50, 100, 200, 500]

# Bulk price tiers: minimum quantity -> discount off the list price.
TIER_DISCOUNT = {100: 0.05, 1000: 0.12, 5000: 0.20}
TIER_OPTIONS = [  # which tiers a product gets (2 or 3 of them); 3 tiers is most common
    (100, 1000, 5000), (100, 1000, 5000), (100, 1000), (1000, 5000), (100, 5000),
]

# --------------------------------------------------------------------------------------
# The 30 fictional suppliers: (name, main category, head-office city)
# --------------------------------------------------------------------------------------

SUPPLIER_TABLE: list[tuple[str, str, str]] = [
    # Packaging (6): these six are designed around demo questions 1 to 5
    ("Quillfern Packaging", "Packaging", "Pune"),
    ("Brindlemoor Cartons", "Packaging", "Pune"),
    ("Tavlora Boxworks", "Packaging", "Mumbai"),
    ("Sundarwick Pack Co", "Packaging", "Chennai"),
    ("Oakhollis Containers", "Packaging", "Hyderabad"),
    ("Pelagrove Packaging", "Packaging", "Delhi"),
    # Office Furniture (4)
    ("Marrowby Seating", "Office Furniture", "Bengaluru"),
    ("Ashgrove Workspaces", "Office Furniture", "Hyderabad"),
    ("Lindenmere Furnishings", "Office Furniture", "Delhi"),
    ("Fennimore Desks", "Office Furniture", "Mumbai"),
    # Electrical (4)
    ("Voltmarsh Electricals", "Electrical", "Chennai"),
    ("Lumenhallow Lighting", "Electrical", "Pune"),
    ("Ampersand Wireworks", "Electrical", "Bengaluru"),
    ("Kilnbrook Power", "Electrical", "Delhi"),
    # Safety Gear (4)
    ("Ironvale Safety", "Safety Gear", "Mumbai"),
    ("Haldenby Protective", "Safety Gear", "Hyderabad"),
    ("Stonewick Safeguard", "Safety Gear", "Chennai"),
    ("Brackenfield Protection", "Safety Gear", "Pune"),
    # Stationery (3)
    ("Inkwhistle Stationers", "Stationery", "Bengaluru"),
    ("Papyrelle Supplies", "Stationery", "Delhi"),
    ("Corvane Office Goods", "Stationery", "Hyderabad"),
    # Cleaning Supplies (3)
    ("Sparkmere Cleaning", "Cleaning Supplies", "Mumbai"),
    ("Tidewell Hygiene", "Cleaning Supplies", "Chennai"),
    ("Dewbright Supplies", "Cleaning Supplies", "Pune"),
    # Industrial Tools (3)
    ("Torquehill Tools", "Industrial Tools", "Bengaluru"),
    ("Anvilmoor Industrial", "Industrial Tools", "Delhi"),
    ("Gearwick Supply", "Industrial Tools", "Hyderabad"),
    # Pantry Supplies (3)
    ("Brewhallow Pantry", "Pantry Supplies", "Mumbai"),
    ("Teaspindle Provisions", "Pantry Supplies", "Delhi"),
    ("Crumbleigh Catering", "Pantry Supplies", "Bengaluru"),
]

# Hand-set values so demo questions 1 to 5 always have a clear answer. Any field left out
# here is drawn at random. "items" fixes the exact products a supplier sells.
#
#   Q1  Pune + corrugated boxes ........ Quillfern, Brindlemoor
#   Q2  ISO 9001 + Chennai <= 5 days ... Quillfern (4), Sundarwick (1), Oakhollis (5)
#       left out on purpose: Brindlemoor (no ISO 9001), Tavlora (7 days),
#       Pelagrove (does not deliver to Chennai)
#   Q3  cheapest of the Q2 three ....... Quillfern (price factor 0.85 vs 1.00 and 1.08)
PACKAGING_SET = [BOX, "Stretch Film Roll 500 mm", "Bubble Wrap Roll 1 m x 50 m",
                 "BOPP Packing Tape 48 mm x 100 m"]
PINNED: dict[str, dict] = {
    "Quillfern Packaging": dict(
        rating=4.3, founded=2004, certs=["ISO 9001", "FSC"], price_factor=0.85,
        delivery={"Pune": 1, "Mumbai": 2, "Bengaluru": 3, "Hyderabad": 3, "Chennai": 4},
        min_order_qty=100, payment_kind="net", payment_value=45, return_days=14,
        restocking_pct=0, warranty_months=6, items=PACKAGING_SET,
    ),
    "Brindlemoor Cartons": dict(
        certs=["ISO 14001", "FSC"],
        delivery={"Pune": 1, "Mumbai": 2, "Hyderabad": 3, "Chennai": 3},
    ),
    "Tavlora Boxworks": dict(
        certs=["ISO 9001"],
        delivery={"Mumbai": 1, "Pune": 2, "Delhi": 5, "Chennai": 7},
    ),
    "Sundarwick Pack Co": dict(
        rating=4.6, founded=1998, certs=["ISO 9001", "ISO 14001"], price_factor=1.00,
        delivery={"Chennai": 1, "Bengaluru": 2, "Hyderabad": 3, "Pune": 5},
        min_order_qty=100, payment_kind="net", payment_value=30, return_days=7,
        restocking_pct=10, warranty_months=3, items=PACKAGING_SET,
    ),
    "Oakhollis Containers": dict(
        rating=3.9, founded=2009, certs=["ISO 9001", "FSC"], price_factor=1.08,
        delivery={"Hyderabad": 1, "Bengaluru": 3, "Mumbai": 4, "Chennai": 5},
        min_order_qty=100, payment_kind="advance", payment_value=50, return_days=10,
        restocking_pct=5, warranty_months=6, items=PACKAGING_SET,
    ),
    "Pelagrove Packaging": dict(
        certs=["ISO 9001", "FSC"],
        delivery={"Delhi": 1, "Mumbai": 4, "Pune": 5},
    ),
}


# --------------------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------------------

@dataclass
class Supplier:
    """One fictional supplier and its policy values."""

    name: str
    category: str
    city: str
    rating: float
    founded: int
    certs: list[str]
    delivery: dict[str, int]  # city -> lead days
    price_factor: float
    min_order_qty: int
    payment_kind: str  # "net" or "advance"
    payment_value: int  # days for "net", percent for "advance"
    return_days: int
    restocking_pct: int
    warranty_months: int


@dataclass
class Product:
    """One product listing. A product belongs to exactly one supplier."""

    sku: str
    name: str
    category: str
    supplier: str
    unit_price: float
    min_order_qty: int
    tiers: list[tuple[int, float]]  # (min quantity, unit price)


# --------------------------------------------------------------------------------------
# Building suppliers and products
# --------------------------------------------------------------------------------------

def build_supplier(rng: random.Random, name: str, category: str, city: str) -> Supplier:
    """Draw random values for a supplier, then overwrite any hand-set (pinned) ones.

    Every value is always drawn, even when it is pinned, so editing a pin does not change
    the random values of the other suppliers.
    """
    allowed = [c for c in CERTIFICATIONS if category in CERT_AFFINITY[c]]
    n_certs = min(rng.choice([0, 1, 1, 2, 2, 3]), len(allowed))
    chosen_certs = rng.sample(allowed, n_certs)

    delivery = {city: rng.randint(1, 2)}  # head-office city is the fastest
    for other in CITIES:
        if other != city and rng.random() < 0.6:
            delivery[other] = rng.randint(2, 8)
    for other in CITIES:  # make sure every supplier covers at least 3 cities
        if len(delivery) >= 3:
            break
        if other not in delivery:
            delivery[other] = rng.randint(2, 8)

    fields = dict(
        rating=round(rng.uniform(2.5, 4.9), 1),
        founded=rng.randint(1985, 2018),
        certs=[c for c in CERTIFICATIONS if c in chosen_certs],
        delivery=delivery,
        price_factor=round(rng.uniform(0.95, 1.25), 3),
        min_order_qty=rng.choice(MIN_ORDER_VALUES),
    )
    kind, value = rng.choice([("net", 15), ("net", 30), ("net", 45), ("net", 60),
                              ("advance", 30), ("advance", 50)])
    fields.update(payment_kind=kind, payment_value=value)
    fields.update(return_days=rng.choice([7, 10, 14, 30]),
                  restocking_pct=rng.choice([0, 5, 10]),
                  warranty_months=rng.choice([3, 6] if category == "Packaging"
                                             else [6, 12, 18, 24]))

    pin = {k: v for k, v in PINNED.get(name, {}).items() if k != "items"}
    fields.update(pin)
    return Supplier(name=name, category=category, city=city, **fields)


def pick_items(rng: random.Random, supplier: Supplier) -> list[tuple[str, float]]:
    """Choose the 4 product types a supplier sells: (name, list price before factor)."""
    pinned_items = PINNED.get(supplier.name, {}).get("items")
    other_category = rng.choice([c for c in ALL_CATEGORIES if c != supplier.category])
    secondary = rng.choice(CATALOG[other_category])
    must_have = [BOX] if supplier.category == "Packaging" else []  # every packaging supplier sells boxes
    pool = [i for i in CATALOG[supplier.category] if i[0] not in must_have]
    drawn = rng.sample(pool, 3 - len(must_have))
    if pinned_items:
        return [(n, ITEM_INFO[n][1]) for n in pinned_items]
    return [(n, ITEM_INFO[n][1]) for n in must_have] + drawn + [secondary]


def build_products(rng: random.Random, suppliers: list[Supplier]) -> list[Product]:
    """Create 4 products per supplier (120 in total) with price tiers."""
    counters = {cat: 0 for cat in ALL_CATEGORIES}
    products: list[Product] = []
    for sup in suppliers:
        pinned = "items" in PINNED.get(sup.name, {})
        for item_name, list_price in pick_items(rng, sup):
            noise = rng.uniform(-0.05, 0.05)
            tier_choice = rng.choice(TIER_OPTIONS)
            if sup.min_order_qty > 100:  # a tier below the minimum order could never be used
                tier_choice = (1000, 5000)
            category = ITEM_INFO[item_name][0]
            counters[category] += 1
            price = round(list_price * sup.price_factor * (1 + (0 if pinned else noise)), 2)
            tiers = [(q, round(price * (1 - TIER_DISCOUNT[q]), 2)) for q in tier_choice]
            products.append(Product(
                sku=f"{SKU_PREFIX[category]}-{counters[category]:03d}",
                name=item_name, category=category, supplier=sup.name,
                unit_price=price, min_order_qty=sup.min_order_qty, tiers=tiers,
            ))
    return products


# --------------------------------------------------------------------------------------
# Policy documents (plain sentences with exact values, no LLM)
# --------------------------------------------------------------------------------------

def days_text(n: int) -> str:
    """'1 day' or '5 days'."""
    return f"{n} day" if n == 1 else f"{n} days"


def payment_label(sup: Supplier) -> str:
    """Short label such as 'Net 45' or '50% advance' (used in the answer key)."""
    if sup.payment_kind == "net":
        return f"Net {sup.payment_value}"
    return f"{sup.payment_value}% advance"


def policy_sections(sup: Supplier) -> dict[str, str]:
    """Write each policy section as plain sentences that name the supplier and give values."""
    n = sup.name
    certs = (f"It holds these certifications: {', '.join(sup.certs)}." if sup.certs
             else "It holds no formal quality certifications.")
    if sup.payment_kind == "net":
        payment = (f"{n} payment terms are Net {sup.payment_value}: payment is due "
                   f"{sup.payment_value} days after the invoice date.")
    else:
        payment = (f"{n} payment terms are advance payment: {sup.payment_value}% of the order "
                   f"value is paid when the order is confirmed and the remaining "
                   f"{100 - sup.payment_value}% is paid before dispatch.")
    fee = ("No restocking fee applies to undamaged returns." if sup.restocking_pct == 0
           else f"A restocking fee of {sup.restocking_pct}% of the item value applies to "
                f"undamaged returns.")
    ordered = sorted(sup.delivery.items(), key=lambda kv: (kv[1], kv[0]))
    times = "; ".join(f"{city} {days_text(d)}" for city, d in ordered)
    return {
        "about": (f"{n} was founded in {sup.founded} and is based in {sup.city}. It mainly "
                  f"supplies {sup.category.lower()}. {certs}"),
        "payment": payment,
        "returns": (f"{n} accepts returns within {sup.return_days} days of delivery if the "
                    f"goods are unused and in their original packaging. {fee} Defective or "
                    f"damaged goods are replaced or refunded in full at no charge."),
        "warranty": (f"{n} gives a {sup.warranty_months}-month warranty on all its products. "
                     f"The warranty covers manufacturing defects from the date of delivery, "
                     f"and covered items are repaired or replaced free of charge."),
        "minimum_order": (f"{n} has a minimum order quantity of {sup.min_order_qty} units per "
                          f"product. Orders for fewer than {sup.min_order_qty} units of a "
                          f"product are not accepted."),
        "delivery": (f"{n} delivers to {len(sup.delivery)} cities. Standard delivery lead "
                     f"times are: {times}."),
    }


def slugify(name: str) -> str:
    """'Quillfern Packaging' -> 'quillfern_packaging'."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def policy_filename(name: str) -> str:
    """File name of a supplier's policy document (also used as DocChunk.source)."""
    return f"{slugify(name)}_policy.txt"


# --------------------------------------------------------------------------------------
# Writing files
# --------------------------------------------------------------------------------------

def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Write a CSV with Unix line endings so the files are identical on every machine."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_all(suppliers: list[Supplier], products: list[Product]) -> None:
    """Write every output file."""
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "categories.csv", ["name"], [[c] for c in ALL_CATEGORIES])
    write_csv(OUTPUT_DIR / "cities.csv", ["name", "state"], [[c, s] for c, s in CITIES.items()])
    write_csv(OUTPUT_DIR / "certifications.csv", ["name"], [[c] for c in CERTIFICATIONS])
    write_csv(OUTPUT_DIR / "suppliers.csv", ["name", "rating", "foundedYear", "city"],
              [[s.name, s.rating, s.founded, s.city] for s in suppliers])
    write_csv(OUTPUT_DIR / "products.csv",
              ["sku", "name", "category", "supplier", "unitPrice", "minOrderQty"],
              [[p.sku, p.name, p.category, p.supplier, f"{p.unit_price:.2f}", p.min_order_qty]
               for p in products])
    write_csv(OUTPUT_DIR / "price_tiers.csv", ["sku", "minQty", "unitPrice"],
              [[p.sku, q, f"{pr:.2f}"] for p in products for q, pr in p.tiers])
    write_csv(OUTPUT_DIR / "supplier_certifications.csv", ["supplier", "certification"],
              [[s.name, c] for s in suppliers for c in s.certs])
    write_csv(OUTPUT_DIR / "supplier_delivery.csv", ["supplier", "city", "leadDays"],
              [[s.name, c, d] for s in suppliers for c, d in sorted(s.delivery.items())])
    write_csv(OUTPUT_DIR / "policy_facts.csv",
              ["supplier", "source", "paymentTerms", "returnDays", "restockingPct",
               "warrantyMonths", "minOrderQty"],
              [[s.name, policy_filename(s.name), payment_label(s), s.return_days,
                s.restocking_pct, s.warranty_months, s.min_order_qty] for s in suppliers])

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    for s in suppliers:
        text = template.format(name=s.name, **policy_sections(s))
        with (POLICY_DIR / policy_filename(s.name)).open("w", newline="\n", encoding="utf-8") as f:
            f.write(text)


def main() -> None:
    """Generate all sample data with seed 42."""
    rng = random.Random(SEED)
    suppliers = [build_supplier(rng, n, c, city) for n, c, city in SUPPLIER_TABLE]
    products = build_products(rng, suppliers)
    write_all(suppliers, products)
    print(f"Wrote {len(suppliers)} suppliers, {len(products)} products and "
          f"{len(suppliers)} policy documents to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
