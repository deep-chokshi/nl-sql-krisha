import argparse
import os
import random
from datetime import date, timedelta
from decimal import Decimal
from typing import List, Dict

from faker import Faker
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# --------- YOUR MODELS IMPORTS (adjust this path to your project) ---------
# These should point to the file where you defined DateDim, ProductDim, etc.
from app.core.database import Base
from app.models.sales_inventory import (
    DateDim,
    ProductDim,
    StoreDim,
    CustomerDim,
    SalesFact,
    InventoryFact,
    StoreType,
)

from app.core.config import settings

# --------- LANGCHAIN / LANGSMITH SETUP ---------
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
# If you already have LANGSMITH_API_KEY, mirror it for LangChain v2
if "LANGCHAIN_API_KEY" not in os.environ and "LANGSMITH_API_KEY" in os.environ:
    os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]
os.environ.setdefault("LANGCHAIN_PROJECT", "nl2sql-synthetic-data")

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field


# ----------------- LLM SCHEMA FOR PRODUCT GENERATION -----------------


class ProductSpec(BaseModel):
    product_name: str = Field(..., description="Realistic product name")
    category: str = Field(..., description="High-level product category")
    subcategory: str = Field(..., description="More specific category or type")
    brand: str = Field(..., description="Plausible brand name")
    base_price: float = Field(..., description="Typical price in the store's currency")
    seasonality_multipliers: List[float] = Field(
        ...,
        description="List of 12 positive floats (one per month Jan..Dec). "
        "Higher values indicate higher demand in that month.",
    )


class ProductList(BaseModel):
    products: List[ProductSpec]


class CustomerSpec(BaseModel):
    customer_name: str = Field(..., description="Full name of the customer")
    email: str = Field(..., description="Email address")
    phone: str = Field(..., description="Phone number")
    gender: str = Field(..., description="Gender (M, F, Other)")
    age_group: str = Field(..., description="Age group (e.g., 18-25, 26-35)")
    city: str = Field(..., description="City name")
    state: str = Field(..., description="State or province")
    country: str = Field(..., description="Country name")
    loyalty_tier: str = Field(..., description="Loyalty tier (Bronze, Silver, Gold, Platinum)")


class CustomerList(BaseModel):
    customers: List[CustomerSpec]


class StoreSpec(BaseModel):
    store_name: str = Field(..., description="Realistic retail store name")
    city: str = Field(..., description="Real city name")
    state: str = Field(..., description="Real state/province corresponding to the city")
    country: str = Field(..., description="Real country corresponding to the city and state")
    region: str = Field(..., description="Geographic region (North, South, East, West, Central)")
    store_type: str = Field(..., description="Store type (ONLINE or OFFLINE)")


class StoreList(BaseModel):
    stores: List[StoreSpec]


# ----------------- LLM HELPER -----------------


def get_llm(provider: str, model: str):
    """
    Return a LangChain chat model based on provider.
    Environment variables expected:
      - OpenAI: OPENAI_API_KEY
      - Anthropic: ANTHROPIC_API_KEY
      - Google: GOOGLE_API_KEY
    """
    provider = provider.lower()
    if provider == "openai":
        return ChatOpenAI(model=model, temperature=0.3)
    elif provider == "anthropic":
        return ChatAnthropic(model=model, temperature=0.3)
    elif provider in ("google", "gemini", "gamin"):
        # "gamin" interpreted as Gemini; user can choose --provider google
        return ChatGoogleGenerativeAI(model=model, temperature=0.3)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def generate_product_catalog_with_llm(
    llm, num_products: int, num_categories: int
) -> List[ProductSpec]:
    """
    Use LLM + LangChain to generate a list of ProductSpec objects.
    """
    parser = JsonOutputParser(pydantic_object=ProductList)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a data generator for a retail store. "
                "Create real product catalogs for a sales and inventory database.",
            ),
            (
                "human",
                "Generate a JSON object with a field 'products', which is a list of "
                "{num_products} distinct products, spread across about {num_categories} "
                "high-level categories. For each product provide:\n"
                "- product_name: real product name\n"
                "- category: high-level category name\n"
                "- subcategory: more specific type\n"
                "- brand: real brand name\n"
                "- base_price: real numeric price (must be positive)\n"
                "- seasonality_multipliers: exactly 12 positive floats, "
                "representing monthly demand multipliers from January to December.\n\n"
                "{format_instructions}",
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser

    try:
        result = chain.invoke(
            {"num_products": num_products, "num_categories": num_categories}
        )

        # Validate result
        if not result or "products" not in result:
            raise ValueError("LLM did not return valid product data")

        products = result["products"]
        if not products or len(products) == 0:
            raise ValueError("LLM returned empty product list")

        # Validate and sanitize each product
        validated_products = []
        for product in products:
            if isinstance(product, dict):
                # Ensure seasonality_multipliers has exactly 12 values
                if "seasonality_multipliers" in product:
                    if len(product["seasonality_multipliers"]) != 12:
                        product["seasonality_multipliers"] = [1.0] * 12
                else:
                    product["seasonality_multipliers"] = [1.0] * 12

                # Ensure base_price is positive
                if "base_price" in product and product["base_price"] <= 0:
                    product["base_price"] = 10.0
                elif "base_price" not in product:
                    product["base_price"] = 10.0

            validated_products.append(product)

        return validated_products

    except Exception as e:
        raise RuntimeError(f"Failed to generate products with LLM: {str(e)}")



def generate_customers_with_llm(llm, num_customers: int) -> List[CustomerSpec]:
    """
    Use LLM to generate realistic customer data with consistent location info.
    """
    parser = JsonOutputParser(pydantic_object=CustomerList)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a data generator for a retail store. "
                "Create realistic customer profiles. "
                "CRITICAL: Ensure that city, state, and country are geographically consistent (e.g., 'Paris', 'Ile-de-France', 'France'). "
                "Do not mix locations (e.g., 'New York', 'California', 'Germany' is WRONG).",
            ),
            (
                "human",
                "Generate a JSON object with a field 'customers', which is a list of "
                "{num_customers} distinct customers. For each customer provide:\n"
                "- customer_name: full name\n"
                "- email: realistic email\n"
                "- phone: realistic phone number\n"
                "- gender: M, F, or Other\n"
                "- age_group: 18-25, 26-35, 36-45, 46-60, or 60+\n"
                "- city: real city name\n"
                "- state: real state/province corresponding to the city\n"
                "- country: real country corresponding to the city and state\n"
                "- loyalty_tier: Bronze, Silver, Gold, or Platinum\n\n"
                "{format_instructions}",
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser

    try:
        # Batch generation if num_customers is large to avoid context limits
        # For now, assuming reasonable batch size or small num_customers
        result = chain.invoke({"num_customers": num_customers})

        # Validate result
        if not result or "customers" not in result:
            raise ValueError("LLM did not return valid customer data")

        customers = result["customers"]
        if not customers or len(customers) == 0:
            raise ValueError("LLM returned empty customer list")

        # Validate each customer has required fields
        validated_customers = []
        for customer in customers:
            if isinstance(customer, dict):
                # Set defaults for missing fields
                if "gender" not in customer or customer["gender"] not in ["M", "F", "Other"]:
                    customer["gender"] = "Other"
                if "age_group" not in customer:
                    customer["age_group"] = "26-35"
                if "loyalty_tier" not in customer or customer["loyalty_tier"] not in ["Bronze", "Silver", "Gold", "Platinum"]:
                    customer["loyalty_tier"] = "Bronze"

            validated_customers.append(customer)

        return validated_customers

    except Exception as e:
        raise RuntimeError(f"Failed to generate customers with LLM: {str(e)}")


def generate_stores_with_llm(llm, num_stores: int) -> List[StoreSpec]:
    """
    Use LLM to generate realistic store data with consistent location info.
    """
    parser = JsonOutputParser(pydantic_object=StoreList)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a data generator for a retail company. "
                "Create realistic retail store profiles with real locations. "
                "CRITICAL: Ensure that city, state, and country are geographically consistent "
                "(e.g., 'New York', 'New York', 'United States' or 'Paris', 'Ile-de-France', 'France'). "
                "Do NOT mix locations (e.g., 'Tokyo', 'California', 'Germany' is WRONG).",
            ),
            (
                "human",
                "Generate a JSON object with a field 'stores', which is a list of "
                "{num_stores} distinct retail stores. For each store provide:\n"
                "- store_name: realistic retail store name (e.g., 'Walmart Downtown', 'Target Central Mall')\n"
                "- city: real city name\n"
                "- state: real state/province corresponding to the city\n"
                "- country: real country corresponding to the city and state\n"
                "- region: geographic region (North, South, East, West, or Central)\n"
                "- store_type: either 'ONLINE' or 'OFFLINE'\n\n"
                "Make sure the locations are diverse and geographically accurate.\n\n"
                "{format_instructions}",
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser

    try:
        result = chain.invoke({"num_stores": num_stores})

        # Validate result
        if not result or "stores" not in result:
            raise ValueError("LLM did not return valid store data")

        stores = result["stores"]
        if not stores or len(stores) == 0:
            raise ValueError("LLM returned empty store list")

        # Validate each store has required fields
        validated_stores = []
        for store in stores:
            if isinstance(store, dict):
                # Validate store_type
                if "store_type" not in store or store["store_type"] not in ["ONLINE", "OFFLINE"]:
                    store["store_type"] = "OFFLINE"  # Default to OFFLINE
                # Validate region
                if "region" not in store or store["region"] not in ["North", "South", "East", "West", "Central"]:
                    store["region"] = "Central"  # Default to Central

            validated_stores.append(store)

        return validated_stores

    except Exception as e:
        raise RuntimeError(f"Failed to generate stores with LLM: {str(e)}")


# ----------------- DATE DIM GENERATION -----------------


def generate_dates(session, years: int):
    """
    Populate DateDim with all days from (today - years) to today.
    """
    end_date = date.today()
    start_date = end_date - timedelta(days=365 * years)

    current = start_date
    while current <= end_date:
        date_key = int(current.strftime("%Y%m%d"))
        year = current.year
        month = current.month
        quarter = (month - 1) // 3 + 1
        # ISO week number (1-53)
        week_of_year = current.isocalendar()[1]
        # Python: Monday=0..Sunday=6
        day_of_week = current.weekday()
        is_weekend = day_of_week >= 5

        # Check if already exists (idempotence)
        existing = session.get(DateDim, date_key)
        if not existing:
            session.add(
                DateDim(
                    date_key=date_key,
                    date=current,
                    year=year,
                    month=month,
                    quarter=quarter,
                    week_of_year=week_of_year,
                    day_of_week=day_of_week,
                    is_weekend=is_weekend,
                )
            )
        current += timedelta(days=1)

    session.commit()


# ----------------- DIMENSION DATA GENERATION -----------------


def generate_stores(session, faker: Faker, num_stores: int = 10):
    """
    OLD method using Faker - generates stores with potentially inconsistent geography.
    Prefer using insert_stores_from_specs with LLM-generated data.
    """
    if session.query(StoreDim).count() > 0:
        return  # assume already populated

    for i in range(num_stores):
        store_type = random.choice([StoreType.ONLINE, StoreType.OFFLINE])
        store = StoreDim(
            store_name=faker.company() + f" Store {i+1}",
            city=faker.city(),
            state=faker.state(),
            country=faker.country(),
            region=random.choice(["North", "South", "East", "West", "Central"]),
            store_type=store_type,
            opening_date=faker.date_between(start_date="-10y", end_date="-1y"),
        )
        session.add(store)
    session.commit()


def insert_stores_from_specs(session, faker: Faker, store_specs: List[StoreSpec]):
    """
    Insert StoreDim rows from LLM-generated specs.
    Uses Faker only for opening_date generation.
    """
    if session.query(StoreDim).count() > 0:
        print("Stores already exist in database, skipping insertion...")
        return

    if not store_specs:
        raise ValueError("No store specs provided")

    inserted_count = 0
    for spec in store_specs:
        try:
            # Handle dict if spec is a dict (from JsonOutputParser result list)
            if isinstance(spec, dict):
                spec = StoreSpec(**spec)

            # Convert store_type string to enum
            store_type = StoreType.ONLINE if spec.store_type == "ONLINE" else StoreType.OFFLINE

            store = StoreDim(
                store_name=spec.store_name,
                city=spec.city,
                state=spec.state,
                country=spec.country,
                region=spec.region,
                store_type=store_type,
                opening_date=faker.date_between(start_date="-10y", end_date="-1y"),
            )
            session.add(store)
            inserted_count += 1
        except Exception as e:
            print(f"Warning: Skipping store due to error: {e}")
            continue

    if inserted_count == 0:
        raise RuntimeError("Failed to insert any stores")

    session.commit()
    print(f"Successfully inserted {inserted_count} stores")


def generate_customers(session, faker: Faker, num_customers: int = 1000):
    if session.query(CustomerDim).count() > 0:
        return

    loyalty_tiers = ["Bronze", "Silver", "Gold", "Platinum"]
    age_groups = ["18-25", "26-35", "36-45", "46-60", "60+"]

    for _ in range(num_customers):
        customer = CustomerDim(
            customer_name=faker.name(),
            email=faker.unique.email(),
            phone=faker.unique.phone_number(),
            gender=random.choice(["M", "F", "Other"]),
            age_group=random.choice(age_groups),
            city=faker.city(),
            state=faker.state(),
            country=faker.country(),
            loyalty_tier=random.choice(loyalty_tiers),
        )
        session.add(customer)
    session.commit()


def insert_customers_from_specs(session, customer_specs: List[CustomerSpec]):
    """
    Insert CustomerDim rows from LLM-generated specs.
    """
    if session.query(CustomerDim).count() > 0:
        print("Customers already exist in database, skipping insertion...")
        return

    if not customer_specs:
        raise ValueError("No customer specs provided")

    inserted_count = 0
    for spec in customer_specs:
        try:
            # Handle dict if spec is a dict (from JsonOutputParser result list)
            if isinstance(spec, dict):
                spec = CustomerSpec(**spec)

            customer = CustomerDim(
                customer_name=spec.customer_name,
                email=spec.email,
                phone=spec.phone,
                gender=spec.gender,
                age_group=spec.age_group,
                city=spec.city,
                state=spec.state,
                country=spec.country,
                loyalty_tier=spec.loyalty_tier,
            )
            session.add(customer)
            inserted_count += 1
        except Exception as e:
            print(f"Warning: Skipping customer due to error: {e}")
            continue

    if inserted_count == 0:
        raise RuntimeError("Failed to insert any customers")

    session.commit()
    print(f"Successfully inserted {inserted_count} customers")


def insert_products_from_specs(session, product_specs: List[ProductSpec]) -> List[ProductDim]:
    """
    Insert ProductDim rows from LLM-generated specs.
    Returns the list of created ProductDim objects (with IDs).
    """
    if not product_specs:
        raise ValueError("No product specs provided")

    products = []
    for spec in product_specs:
        try:
            if isinstance(spec, dict):
                spec = ProductSpec(**spec)

            # Validate price is positive
            base_price = float(spec.base_price)
            if base_price <= 0:
                print(f"Warning: Invalid price {base_price} for product {spec.product_name}, using default 10.0")
                base_price = 10.0

            product = ProductDim(
                product_name=spec.product_name,
                category=spec.category,
                subcategory=spec.subcategory,
                brand=spec.brand,
                unit_price=Decimal(str(base_price)),
                cost_price=Decimal(str(base_price)) * Decimal("0.7"),
                active_flag=True,
            )
            session.add(product)
            products.append(product)
        except Exception as e:
            print(f"Warning: Skipping product due to error: {e}")
            continue

    if not products:
        raise RuntimeError("Failed to insert any products")

    session.commit()
    # Refresh all products to get their IDs
    for product in products:
        session.refresh(product)

    print(f"Successfully inserted {len(products)} products")
    return products


# ----------------- SEASONALITY & SALES GENERATION -----------------


def build_product_seasonality_map(
    products: List[ProductDim], specs: List[ProductSpec]
) -> Dict[int, List[float]]:
    """
    Map product_id -> 12 month multipliers (Jan..Dec).
    """
    if not products:
        raise ValueError("No products provided to build seasonality map")

    multipliers = {}
    by_name = {p.product_name: p for p in products}

    for spec in specs:
        try:
            # Handle dict if spec is a dict (from JsonOutputParser result list)
            if isinstance(spec, dict):
                spec = ProductSpec(**spec)

            product = by_name.get(spec.product_name)
            if product:
                # Ensure length 12
                m = spec.seasonality_multipliers
                if not m or len(m) != 12:
                    # fallback: if wrong length, make it uniform
                    m = [1.0] * 12
                # Ensure all multipliers are positive
                m = [max(0.1, float(val)) for val in m]
                multipliers[product.product_id] = m
            else:
                print(f"Warning: Product '{spec.product_name}' from spec not found in database")
        except Exception as e:
            print(f"Warning: Error processing seasonality for product: {e}")
            continue

    # If no multipliers were created, use default for all products
    if not multipliers:
        print("Warning: No seasonality multipliers matched, using defaults")
        for p in products:
            multipliers[p.product_id] = [1.0] * 12

    return multipliers


def generate_sales_and_inventory(
    session,
    years: int,
    avg_daily_transactions: int,
    product_specs: List[ProductSpec],
    products: List[ProductDim],
):
    """
    Generate sales and inventory data with seasonality.
    Includes comprehensive error handling and validation.
    """
    faker = Faker()
    rng = random.Random(42)

    # Validate inputs
    if not products:
        raise ValueError("No products provided for sales generation")
    if not product_specs:
        raise ValueError("No product specs provided for sales generation")
    if avg_daily_transactions <= 0:
        raise ValueError("Average daily transactions must be positive")

    # Query dimensions
    dates = session.query(DateDim).order_by(DateDim.date).all()
    stores = session.query(StoreDim).all()
    customers = session.query(CustomerDim).all()

    # Validate all dimensions exist
    if not dates:
        raise RuntimeError("No dates found in DateDim. Please generate dates first.")
    if not stores:
        raise RuntimeError("No stores found in StoreDim. Please generate stores first.")
    if not customers:
        raise RuntimeError("No customers found in CustomerDim. Please generate customers first.")

    print(f"Generating sales for {len(dates)} dates, {len(products)} products, {len(stores)} stores, {len(customers)} customers")

    product_seasonality = build_product_seasonality_map(products, product_specs)

    # Assign each product a base daily demand
    product_base_demand = {
        p.product_id: rng.uniform(5, 50) for p in products
    }

    # Inventory tracking: product_id -> store_id -> current_stock
    current_stock = {
        p.product_id: {s.store_id: rng.randint(50, 300) for s in stores} for p in products
    }

    total_dates = len(dates)
    for idx, d in enumerate(dates, 1):
        # Daily number of transactions ~ Poisson around avg_daily_transactions
        # Simple approximation using normal-ish variation
        day_txn = max(
            0,
            int(rng.gauss(avg_daily_transactions, avg_daily_transactions * 0.3)),
        )

        is_weekend = d.is_weekend
        weekend_factor = 1.2 if is_weekend else 0.9

        # Precompute product weights for this date (for sampling)
        month_idx = d.month - 1
        weights = []
        product_ids = []
        for p in products:
            season = product_seasonality.get(p.product_id, [1.0] * 12)
            base_d = product_base_demand[p.product_id]
            w = base_d * season[month_idx] * weekend_factor
            if w < 0:
                w = 0.1
            weights.append(w)
            product_ids.append(p.product_id)

        weight_sum = sum(weights) or 1.0
        weights = [w / weight_sum for w in weights]

        # We'll accumulate total quantity sold per product+store for inventory
        daily_sales_qty = {
            p.product_id: {s.store_id: 0 for s in stores} for p in products
        }

        # Generate sales_fact rows for this date
        for _ in range(day_txn):
            # Choose product based on seasonal weights
            product_id = rng.choices(product_ids, weights=weights, k=1)[0]
            product = next(p for p in products if p.product_id == product_id)

            store = rng.choice(stores)
            customer = rng.choice(customers)

            quantity = rng.randint(1, 5)
            unit_price = Decimal(str(product.unit_price or Decimal("10.00")))
            # random discount between 0 and 30%
            discount_rate = Decimal(str(rng.uniform(0, 0.3)))
            gross = unit_price * quantity
            discount_amount = (gross * discount_rate).quantize(Decimal("0.01"))
            net = (gross - discount_amount).quantize(Decimal("0.01"))

            session.add(
                SalesFact(
                    date_key=d.date_key,
                    product_id=product.product_id,
                    store_id=store.store_id,
                    customer_id=customer.customer_id,
                    quantity_sold=quantity,
                    selling_price=unit_price,
                    discount_amount=discount_amount,
                    total_amount=net,
                )
            )

            daily_sales_qty[product.product_id][store.store_id] += quantity

        session.commit()

        # Generate inventory_fact rows per product+store for this date
        for p in products:
            for s in stores:
                opening = current_stock[p.product_id][s.store_id]

                # Replenish occasionally when stock is low
                if opening < 50:
                    stock_added = rng.randint(50, 150)
                else:
                    stock_added = rng.randint(0, 30)

                sales_qty = daily_sales_qty[p.product_id][s.store_id]
                # adjustments (damage, shrinkage, returns)
                extra_removed = rng.randint(0, 5)
                stock_removed = sales_qty + extra_removed

                closing = max(0, opening + stock_added - stock_removed)
                current_stock[p.product_id][s.store_id] = closing

                session.add(
                    InventoryFact(
                        date_key=d.date_key,
                        product_id=p.product_id,
                        store_id=s.store_id,
                        opening_stock=opening,
                        stock_added=stock_added,
                        stock_removed=stock_removed,
                        closing_stock=closing,
                    )
                )

        session.commit()

        # Progress indicator
        if idx % 10 == 0 or idx == total_dates:
            print(f"Progress: {idx}/{total_dates} dates processed ({100*idx//total_dates}%)")


# ----------------- MAIN SCRIPT ENTRYPOINT -----------------


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic seasonal sales & inventory data using LLM + Faker."
    )

    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="SQLAlchemy database URL (default: sqlite:///./sales_inventory.db)",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=1,
        required=True,
        help="How many past years of historical data to generate.",
    )
    parser.add_argument(
        "--num-stores",
        type=int,
        default=10,
        help="How many stores to generate via LLM.",
    )
    parser.add_argument(
        "--num-customers",
        type=int,
        default=10,
        help="How many customers to generate via LLM.",
    )
    parser.add_argument(
        "--num-products",
        type=int,
        default=10,
        help="How many products to generate via LLM.",
    )
    parser.add_argument(
        "--num-categories",
        type=int,
        default=3,
        help="Approximate number of high-level categories.",
    )
    parser.add_argument(
        "--avg-daily-transactions",
        type=int,
        default=10,
        help="Average number of sales transactions per day.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "anthropic", "google", "gemini", "gamin"],
        default="gemini",
        help="LLM provider to use.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-pro",
        help="LLM model name (depends on provider).",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    faker = Faker()

    try:
        # ---- LangChain / LangSmith env from settings ----
        if settings.LANGCHAIN_TRACING_V2:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
        if settings.LANGCHAIN_API_KEY:
            os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
        if settings.LANGCHAIN_PROJECT:
            os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT

        if settings.GOOGLE_API_KEY:
            os.environ["GOOGLE_API_KEY"] = settings.GOOGLE_API_KEY

        if settings.OPENAI_API_KEY:
            os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY

        if settings.ANTHROPIC_API_KEY:
            os.environ["ANTHROPIC_API_KEY"] = settings.ANTHROPIC_API_KEY

        print("Using provider={}, model={} for product generation...".format(args.provider, args.model))
        # print(settings.GOOGLE_API_KEY) # Commenting out sensitive print

        # ---- DB engine & session using Settings ----
        database_url = args.database_url or settings.SQLALCHEMY_DATABASE_URL
        if not database_url:
            raise RuntimeError("No database URL configured (SQLALCHEMY_DATABASE_URL or --database-url).")

        engine = create_engine(database_url)
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()

        # 1. Dates
        print("Generating date dimension...")
        generate_dates(session, years=args.years)

        # 2. Initialize LLM for all generations
        print(f"Using provider={args.provider}, model={args.model} for generation...")
        llm = get_llm(args.provider, args.model)

        # 3. Stores via LLM
        print("Generating stores...")
        store_specs = generate_stores_with_llm(llm, num_stores=args.num_stores)
        insert_stores_from_specs(session, faker=faker, store_specs=store_specs)

        # 4. Customers via LLM
        print("Generating customers...")
        customer_specs = generate_customers_with_llm(llm, num_customers=args.num_customers)
        insert_customers_from_specs(session, customer_specs)

        # 5. Products via LLM
        print("Generating products...")
        product_specs = generate_product_catalog_with_llm(
            llm, num_products=args.num_products, num_categories=args.num_categories
        )

        print("Inserting products into DB...")
        products = insert_products_from_specs(session, product_specs)

        # 6. Sales & inventory with seasonality
        print("Generating seasonal sales & inventory data...")
        generate_sales_and_inventory(
            session,
            years=args.years,
            avg_daily_transactions=args.avg_daily_transactions,
            product_specs=product_specs,
            products=products,
        )

        print("Done! Synthetic data generated.")

    except ValueError as e:
        print(f"\n [X] Validation Error: {e}")
        print("Please check your input parameters and try again.")
        raise
    except RuntimeError as e:
        print(f"\n [X] Runtime Error: {e}")
        print("Please check your database connection and data generation process.")
        raise
    except Exception as e:
        print(f"\n [X] Unexpected Error: {e}")
        print("Please check the error message above and your configuration.")
        import traceback
        traceback.print_exc()
        raise
    finally:
        # Clean up session if it exists
        try:
            if 'session' in locals():
                session.close()
        except:
            pass


if __name__ == "__main__":
    main()
