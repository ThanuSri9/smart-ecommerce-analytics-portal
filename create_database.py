# argparse reads command-line options (here only --replace).
import argparse
import random
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "data" / "ecommerce.db"
SCHEMA_PATH = PROJECT_DIR / "data" / "schema.sql"

# Fixed seed: the 'random' data is identical on every computer, so tests and examples are repeatable.
RANDOM_SEED = 42
ORDER_COUNT = 700
CUSTOMER_COUNT = 80
FIRST_ORDER_DATE = date(2024, 11, 1)
LAST_ORDER_DATE = date(2026, 11, 10)
PENDING_CUTOFF = date(2026, 11, 1)
DATA_SOURCE_LABEL = "SAMPLE DATA - randomly generated for demonstration, not real business data"

# name, category, unit price, estimated unit cost
# Hand-typed so the product names look realistic. Each tuple is
# (name, category, price, estimated cost). Customer names and cities follow below.
PRODUCTS = [
    ("Wireless Earbuds", "Electronics", 59.99, 32.00),
    ("Bluetooth Speaker", "Electronics", 45.00, 24.00),
    ("USB-C Charger", "Electronics", 24.99, 10.00),
    ("Phone Case", "Electronics", 14.99, 4.00),
    ("Smart Watch", "Electronics", 129.99, 78.00),
    ("HD Webcam", "Electronics", 49.99, 27.00),
    ("Portable Power Bank", "Electronics", 34.99, 18.00),
    ("Gaming Mouse", "Electronics", 39.99, 21.00),
    ("Air Fryer", "Home & Kitchen", 89.99, 52.00),
    ("Coffee Maker", "Home & Kitchen", 64.99, 38.00),
    ("Chef Knife Set", "Home & Kitchen", 74.99, 40.00),
    ("Non-stick Pan", "Home & Kitchen", 29.99, 15.00),
    ("Electric Kettle", "Home & Kitchen", 34.99, 19.00),
    ("Storage Container Set", "Home & Kitchen", 19.99, 8.00),
    ("Blender", "Home & Kitchen", 54.99, 30.00),
    ("Cotton T-Shirt", "Clothing", 19.99, 7.00),
    ("Denim Jeans", "Clothing", 49.99, 24.00),
    ("Hoodie", "Clothing", 39.99, 18.00),
    ("Running Shoes", "Clothing", 79.99, 44.00),
    ("Winter Jacket", "Clothing", 99.99, 55.00),
    ("Wool Socks", "Clothing", 12.99, 4.00),
    ("Baseball Cap", "Clothing", 17.99, 6.00),
    ("Yoga Mat", "Sports & Outdoors", 24.99, 10.00),
    ("Water Bottle", "Sports & Outdoors", 17.99, 6.00),
    ("Dumbbell Set", "Sports & Outdoors", 69.99, 38.00),
    ("Camping Tent", "Sports & Outdoors", 119.99, 68.00),
    ("Resistance Bands", "Sports & Outdoors", 14.99, 5.00),
    ("Hiking Backpack", "Sports & Outdoors", 59.99, 31.00),
    ("Face Moisturizer", "Beauty", 22.99, 8.00),
    ("Sunscreen SPF 50", "Beauty", 15.99, 6.00),
    ("Shampoo", "Beauty", 12.99, 5.00),
    ("Perfume", "Beauty", 64.99, 26.00),
    ("Lip Balm Set", "Beauty", 9.99, 3.00),
    ("Hair Dryer", "Beauty", 44.99, 23.00),
    ("Notebook Pack", "Office Supplies", 11.99, 4.00),
    ("Gel Pen Set", "Office Supplies", 8.99, 3.00),
    ("Desk Lamp", "Office Supplies", 29.99, 14.00),
    ("Office Chair", "Office Supplies", 149.99, 88.00),
    ("Stapler", "Office Supplies", 12.99, 5.00),
    ("Desk Organizer", "Office Supplies", 18.99, 8.00),
]

FIRST_NAMES = [
    "Olivia", "Liam", "Emma", "Noah", "Ava", "Ethan", "Sophia", "Mason", "Isabella", "Lucas",
    "Mia", "Logan", "Amelia", "James", "Harper", "Aiden", "Evelyn", "Jack", "Abigail", "Owen",
]
LAST_NAMES = [
    "Smith", "Johnson", "Brown", "Davis", "Miller", "Wilson", "Moore", "Taylor", "Anderson", "Thomas",
    "Jackson", "White", "Harris", "Martin", "Thompson", "Garcia", "Martinez", "Clark",
]
CITIES = [
    ("Wichita", "KS"), ("Austin", "TX"), ("Denver", "CO"), ("Seattle", "WA"), ("Chicago", "IL"),
    ("Boston", "MA"), ("Atlanta", "GA"), ("Phoenix", "AZ"), ("Portland", "OR"), ("Miami", "FL"),
]


def build_categories():
    names = []
    # Unpacking: take the category from each tuple and ignore the other three values with '_'.
    for _, category, _, _ in PRODUCTS:
        if category not in names:
            names.append(category)
    return names


# Creates the product rows and PLANS the stock situation, so questions like
# 'Which products need restocking?' have a real answer.
def build_products(rng, category_names):
    popularity = [rng.uniform(0.3, 3.0) for _ in PRODUCTS]
    ranked = sorted(range(len(PRODUCTS)), key=lambda index: popularity[index], reverse=True)
    # The 6 most popular products get LOW stock; positions 11-12 get ZERO stock;
    # the 4 least popular are OVERSTOCKED. [:6] = first six, [-4:] = last four.
    low_stock = set(ranked[:6])
    out_of_stock = set(ranked[10:12])
    overstocked = set(ranked[-4:])

    rows = []
    # enumerate gives a counter (index) together with each tuple.
    for index, (name, category, price, cost) in enumerate(PRODUCTS):
        reorder_level = rng.randint(15, 40)
        if index in low_stock:
            stock = rng.randint(1, reorder_level - 1)
        elif index in out_of_stock:
            stock = 0
        elif index in overstocked:
            stock = reorder_level * 6
        else:
            stock = rng.randint(reorder_level, reorder_level * 3)
        category_id = category_names.index(category) + 1
        rows.append((index + 1, name, category_id, price, cost, stock, reorder_level))
    return rows, popularity


def build_customers(rng):
    # List comprehension with two loops: every first name paired with every last name.
    combinations = [(first, last) for first in FIRST_NAMES for last in LAST_NAMES]
    # sample picks 80 different pairs, so no customer is repeated.
    chosen = rng.sample(combinations, CUSTOMER_COUNT)
    rows = []
    for customer_id, (first, last) in enumerate(chosen, start=1):
        city, state = rng.choice(CITIES)
        signup = date(2024, 6, 1) + timedelta(days=rng.randint(0, 150))
        # Made-up emails at example.com. They are fake, but they are good for testing the email protection.
        email = f"{first.lower()}.{last.lower()}{customer_id}@example.com"
        rows.append((customer_id, first, last, email, city, state, signup.isoformat()))
    return rows


def build_orders(rng, products, popularity):
    span = (LAST_ORDER_DATE - FIRST_ORDER_DATE).days
    order_dates = sorted(FIRST_ORDER_DATE + timedelta(days=rng.randint(0, span)) for _ in range(ORDER_COUNT))
    product_indexes = list(range(len(products)))

    orders = []
    items = []
    for order_id, order_date in enumerate(order_dates, start=1):
        # Recent orders: 70% Pending, 30% Completed.
        # Older orders: 92% Completed, 8% Cancelled. rng.random() < 0.7 is true about 70% of the time.
        if order_date >= PENDING_CUTOFF:
            status = "Pending" if rng.random() < 0.7 else "Completed"
        else:
            status = "Completed" if rng.random() < 0.92 else "Cancelled"
        orders.append((order_id, rng.randint(1, CUSTOMER_COUNT), order_date.isoformat(), status))

        item_count = rng.choices([1, 2, 3], weights=[60, 30, 10])[0]
        chosen = []
        # Keep picking until there are enough DIFFERENT products (the same product twice is not allowed in one order).
        while len(chosen) < item_count:
            index = rng.choices(product_indexes, weights=popularity)[0]
            if index not in chosen:
                chosen.append(index)
        for index in chosen:
            product = products[index]
            # Each item copies the product's price at order time (product[3]),
            # so an old order stays correct even if the product price changes later.
            items.append((order_id, product[0], rng.randint(1, 3), product[3]))
    return orders, items


# Builds everything in memory first, then writes it to the file.
def create_database(database_path=DATABASE_PATH):
    rng = random.Random(RANDOM_SEED)
    category_names = build_categories()
    products, popularity = build_products(rng, category_names)
    customers = build_customers(rng)
    orders, items = build_orders(rng, products, popularity)

    Path(database_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection:
        # SQLite only enforces foreign keys if this is switched on.
        connection.execute("PRAGMA foreign_keys = ON")
        # Runs data/schema.sql: creates the tables and their rules (CHECK, UNIQUE, REFERENCES).
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        # A transaction: either ALL inserts are saved, or none if something fails.
        with connection:
            # executemany inserts many rows at once. The ? are placeholders filled from the list, which is the safe way.
            connection.executemany(
                "INSERT INTO categories (category_id, name) VALUES (?, ?)",
                list(enumerate(category_names, start=1)),
            )
            connection.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", products)
            connection.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)", customers)
            connection.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
            connection.executemany(
                "INSERT INTO order_items (order_id, product_id, quantity, unit_price) VALUES (?, ?, ?, ?)",
                items,
            )
            connection.execute(
                "INSERT INTO app_metadata (key, value) VALUES ('data_source', ?)", (DATA_SOURCE_LABEL,)
            )

        # Self-check after building: the file must be healthy and every foreign key must point to a real row.
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("The new database failed the integrity check.")
        if connection.execute("PRAGMA foreign_key_check").fetchall():
            raise RuntimeError("The new database has broken foreign keys.")


def count_rows(database_path):
    counts = {}
    with closing(sqlite3.connect(database_path)) as connection:
        for table in ["categories", "products", "customers", "orders", "order_items"]:
            counts[table] = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return counts


def main():
    parser = argparse.ArgumentParser(description="Create the sample e-commerce database.")
    # store_true: --replace is a switch that is True only if typed on the command line.
    parser.add_argument("--replace", action="store_true", help="delete and rebuild an existing database")
    args = parser.parse_args()

    # Safety: never overwrite an existing database unless --replace is given.
    if DATABASE_PATH.exists():
        if not args.replace:
            print(f"{DATABASE_PATH} already exists. Run again with --replace to rebuild it.")
            return 1
        DATABASE_PATH.unlink()

    create_database(DATABASE_PATH)
    print(f"Created {DATABASE_PATH}")
    for table, count in count_rows(DATABASE_PATH).items():
        print(f"  {table}: {count}")
    return 0


# True only when this file is run directly, not when a test imports it.
# SystemExit turns main()'s return value into the exit code.
if __name__ == "__main__":
    raise SystemExit(main())
