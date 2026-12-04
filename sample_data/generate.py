"""Generate the synthetic e-commerce sample dataset (stdlib only, fixed seed).

Run from the repo root:  python sample_data/generate.py
Writes sample_data/ecommerce/{customers,products,orders}.csv. All data is invented.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 20250101
OUT = Path(__file__).resolve().parent / "ecommerce"

COUNTRIES = [
    ("United States", 0.30),
    ("United Kingdom", 0.12),
    ("Germany", 0.11),
    ("France", 0.09),
    ("Spain", 0.08),
    ("Canada", 0.08),
    ("Australia", 0.06),
    ("Brazil", 0.06),
    ("Mexico", 0.05),
    ("Japan", 0.05),
]
SEGMENTS = [("Consumer", 0.70), ("Small Business", 0.22), ("Enterprise", 0.08)]
CHANNELS = [("Web", 0.45), ("Mobile App", 0.30), ("Marketplace", 0.17), ("Retail Store", 0.08)]
CATALOG = {
    "Electronics": [
        ("Wireless Earbuds", 59),
        ("Smartwatch", 199),
        ("Bluetooth Speaker", 79),
        ("4K Monitor", 329),
        ("Mechanical Keyboard", 119),
        ("USB-C Hub", 45),
    ],
    "Home & Kitchen": [
        ("Espresso Machine", 249),
        ("Air Fryer", 129),
        ("Chef Knife Set", 89),
        ("Robot Vacuum", 299),
        ("Ceramic Cookware Set", 159),
    ],
    "Sports & Outdoors": [
        ("Yoga Mat", 35),
        ("Running Shoes", 120),
        ("Camping Tent", 210),
        ("Adjustable Dumbbells", 249),
        ("Insulated Bottle", 29),
    ],
    "Fashion": [
        ("Denim Jacket", 89),
        ("Leather Backpack", 149),
        ("Wool Sweater", 75),
        ("Sneakers", 95),
        ("Sunglasses", 129),
    ],
    "Beauty": [
        ("Vitamin C Serum", 32),
        ("Hair Dryer", 89),
        ("Fragrance Set", 68),
        ("Skincare Kit", 54),
    ],
    "Books": [
        ("Data Science Handbook", 45),
        ("Mystery Novel Box Set", 39),
        ("Cookbook", 29),
        ("Children's Picture Book", 15),
    ],
    "Toys & Games": [
        ("Building Blocks Set", 69),
        ("Board Game", 39),
        ("RC Car", 79),
        ("Puzzle 1000pc", 22),
    ],
}
# Relative order volume per month (seasonality, holiday peak).
MONTH_WEIGHT = [0.8, 0.75, 0.9, 0.9, 0.95, 0.9, 0.95, 1.0, 1.0, 1.1, 1.5, 1.8]


def pick(rng: random.Random, weighted: list[tuple[str, float]]) -> str:
    return rng.choices([v for v, _ in weighted], weights=[w for _, w in weighted])[0]


def main(n_customers: int = 600, n_orders: int = 4000) -> None:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    products = []
    pid = 1
    for category, items in CATALOG.items():
        for name, price in items:
            cost = round(price * rng.uniform(0.45, 0.7), 2)
            products.append((f"P{pid:03d}", name, category, cost, float(price)))
            pid += 1

    customers = []
    for i in range(1, n_customers + 1):
        signup = date(2023, 1, 1) + timedelta(days=rng.randint(0, 900))
        customers.append(
            (f"C{i:04d}", pick(rng, COUNTRIES), pick(rng, SEGMENTS), signup.isoformat())
        )

    # Popularity weights: cheaper items sell more often.
    weights = [1 / (p[4] ** 0.5) for p in products]
    days_by_month: list[list[date]] = [[] for _ in range(12)]
    d = date(2025, 1, 1)
    while d.year == 2025:
        days_by_month[d.month - 1].append(d)
        d += timedelta(days=1)

    orders = []
    for i in range(1, n_orders + 1):
        month = rng.choices(range(12), weights=MONTH_WEIGHT)[0]
        day = rng.choice(days_by_month[month])
        customer = rng.choice(customers)
        product = rng.choices(products, weights=weights)[0]
        segment = customer[2]
        qty = rng.choice([1, 1, 1, 1, 2, 2, 3]) * (
            rng.choice([1, 2, 5]) if segment != "Consumer" else 1
        )
        discount = rng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.2])
        if month >= 10:
            discount = min(0.3, discount + 0.05)
        unit_price = product[4]
        revenue = round(qty * unit_price * (1 - discount), 2)
        orders.append(
            (
                f"O{i:05d}",
                day.isoformat(),
                customer[0],
                product[0],
                qty,
                unit_price,
                discount,
                pick(rng, CHANNELS),
                revenue,
            )
        )
    orders.sort(key=lambda o: (o[1], o[0]))

    def write(name: str, header: list[str], rows: list[tuple]) -> None:
        with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(rows)

    write("customers.csv", ["customer_id", "country", "segment", "signup_date"], customers)
    write(
        "products.csv",
        ["product_id", "product_name", "category", "unit_cost", "list_price"],
        products,
    )
    write(
        "orders.csv",
        [
            "order_id",
            "order_date",
            "customer_id",
            "product_id",
            "quantity",
            "unit_price",
            "discount",
            "channel",
            "revenue",
        ],
        orders,
    )
    print(
        f"Wrote {len(customers)} customers, {len(products)} products, {len(orders)} orders to {OUT}"
    )


if __name__ == "__main__":
    main()
