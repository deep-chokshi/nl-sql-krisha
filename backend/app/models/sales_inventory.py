from sqlalchemy import (
    Column,
    Integer,
    String,
    Numeric,
    Date,
    ForeignKey,
    Boolean,
    Enum as SAEnum,
    CheckConstraint,
    Index,
)
from sqlalchemy.orm import relationship
from app.core.database import Base
import enum


class StoreType(str, enum.Enum):
    """Enumeration for store types."""
    ONLINE = "online"
    OFFLINE = "offline"


class DateDim(Base):
    """
    Dimension table for dates.
    """
    __tablename__ = "date_dim"
    __table_args__ = (
        CheckConstraint('month BETWEEN 1 AND 12', name='check_month_range'),
        CheckConstraint('quarter BETWEEN 1 AND 4', name='check_quarter_range'),
        CheckConstraint('week_of_year BETWEEN 1 AND 53', name='check_week_of_year_range'),
        CheckConstraint('day_of_week BETWEEN 0 AND 6', name='check_day_of_week_range'),
        Index('idx_date_year_month', 'year', 'month'),
        Index('idx_date_year_week', 'year', 'week_of_year'),
        Index('idx_date_date', 'date'),
    )

    # surrogate key, e.g., 20250101
    date_key = Column(Integer, primary_key=True)
    date = Column(Date, nullable=False)
    year = Column(Integer, nullable=False)
    month = Column(Integer, nullable=False)
    quarter = Column(Integer, nullable=False)
    week_of_year = Column(Integer, nullable=False)
    # convention: 0 = Monday ... 6 = Sunday (document this for NL2SQL)
    day_of_week = Column(Integer, nullable=False)
    is_weekend = Column(Boolean, nullable=False, default=False)

    # ORM relationships (optional but handy)
    sales = relationship("SalesFact", back_populates="date")
    inventory = relationship("InventoryFact", back_populates="date")


class ProductDim(Base):
    """
    Dimension table for products.
    """
    __tablename__ = "product_dim"
    __table_args__ = (
        CheckConstraint('unit_price >= 0', name='check_unit_price_positive'),
        CheckConstraint('cost_price >= 0', name='check_cost_price_positive'),
    )

    product_id = Column(Integer, primary_key=True, autoincrement=True)
    product_name = Column(String, nullable=False, index=True)
    category = Column(String, index=True)
    subcategory = Column(String)
    brand = Column(String)
    # Use Numeric for money
    unit_price = Column(Numeric(10, 2), nullable=True)
    cost_price = Column(Numeric(10, 2), nullable=True)
    active_flag = Column(Boolean, nullable=False, default=True)

    sales = relationship("SalesFact", back_populates="product")
    inventory = relationship("InventoryFact", back_populates="product")


class StoreDim(Base):
    """
    Dimension table for stores.
    """
    __tablename__ = "store_dim"

    store_id = Column(Integer, primary_key=True, autoincrement=True)
    store_name = Column(String, nullable=False, unique=True)
    city = Column(String, index=True)
    state = Column(String, index=True)
    country = Column(String, index=True)
    region = Column(String)
    store_type = Column(SAEnum(StoreType, name="store_type_enum"), nullable=False)
    opening_date = Column(Date)

    sales = relationship("SalesFact", back_populates="store")
    inventory = relationship("InventoryFact", back_populates="store")


class CustomerDim(Base):
    """
    Dimension table for customers.
    """
    __tablename__ = "customer_dim"

    customer_id = Column(Integer, primary_key=True, autoincrement=True)
    customer_name = Column(String, nullable=False)
    email = Column(String, index=True)
    phone = Column(String, index=True)
    gender = Column(String)
    age_group = Column(String)
    city = Column(String)
    state = Column(String)
    country = Column(String)
    loyalty_tier = Column(String)

    sales = relationship("SalesFact", back_populates="customer")


class SalesFact(Base):
    """
    Fact table for sales transactions.
    """
    __tablename__ = "sales_fact"
    __table_args__ = (
        CheckConstraint('quantity_sold >= 0', name='check_quantity_sold_positive'),
        CheckConstraint('selling_price >= 0', name='check_selling_price_positive'),
        CheckConstraint('discount_amount >= 0', name='check_discount_amount_positive'),
        CheckConstraint('total_amount >= 0', name='check_total_amount_positive'),
        Index('idx_sales_product_store', 'product_id', 'store_id'),
        Index('idx_sales_date_product', 'date_key', 'product_id'),
    )

    sales_id = Column(Integer, primary_key=True, autoincrement=True)

    date_key = Column(Integer, ForeignKey("date_dim.date_key"), nullable=False, index=True)
    product_id = Column(Integer, ForeignKey("product_dim.product_id"), nullable=False, index=True)
    store_id = Column(Integer, ForeignKey("store_dim.store_id"), nullable=False, index=True)
    customer_id = Column(Integer, ForeignKey("customer_dim.customer_id"), nullable=True, index=True)

    quantity_sold = Column(Integer, nullable=False)
    # Use Numeric for monetary values
    selling_price = Column(Numeric(10, 2), nullable=False)
    discount_amount = Column(Numeric(10, 2), nullable=False, default=0)
    # total_amount after discount
    total_amount = Column(Numeric(10, 2), nullable=False)

    # ORM relationships
    date = relationship("DateDim", back_populates="sales") 
    product = relationship("ProductDim", back_populates="sales")
    store = relationship("StoreDim", back_populates="sales")
    customer = relationship("CustomerDim", back_populates="sales")


class InventoryFact(Base):
    """
    Fact table for inventory snapshots.
    """
    __tablename__ = "inventory_fact"
    __table_args__ = (
        CheckConstraint('opening_stock >= 0', name='check_opening_stock_positive'),
        CheckConstraint('stock_added >= 0', name='check_stock_added_positive'),
        CheckConstraint('stock_removed >= 0', name='check_stock_removed_positive'),
        CheckConstraint('closing_stock >= 0', name='check_closing_stock_positive'),
        Index('idx_inventory_product_store_date', 'product_id', 'store_id', 'date_key'),
    )

    inventory_id = Column(Integer, primary_key=True, autoincrement=True)

    date_key = Column(Integer, ForeignKey("date_dim.date_key"), nullable=False, index=True)
    product_id = Column(Integer, ForeignKey("product_dim.product_id"), nullable=False, index=True)
    store_id = Column(Integer, ForeignKey("store_dim.store_id"), nullable=False, index=True)

    opening_stock = Column(Integer, nullable=False)
    stock_added = Column(Integer, nullable=False, default=0)
    stock_removed = Column(Integer, nullable=False, default=0)
    closing_stock = Column(Integer, nullable=False)

    # ORM relationships
    date = relationship("DateDim", back_populates="inventory")
    product = relationship("ProductDim", back_populates="inventory")
    store = relationship("StoreDim", back_populates="inventory")
