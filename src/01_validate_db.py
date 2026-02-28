# 01_db_setup.py
# Connects to PostgreSQL and validates the database
# Run this AFTER docker-compose up to confirm everything loaded


import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Load credentials from .env file
load_dotenv()

# Build the connection string from environment variables
DB_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER')}:"
    f"{os.getenv('POSTGRES_PASSWORD')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB')}"
)


def get_engine():
    """Create and return a SQLAlchemy engine."""
    return create_engine(DB_URL)


def validate_database():
    """Run a full validation report on the TCS database."""
    engine = get_engine()

    print("=" * 60)
    print("TCS DATABASE VALIDATION REPORT")
    print("=" * 60)

    with engine.connect() as conn:
        # 1. Check the table exists and count rows
        result = conn.execute(text("SELECT COUNT(*) FROM tcs_fee_records"))
        row_count = result.scalar()
        print(f"\nTotal rows loaded: {row_count}")
        assert row_count == 2280, f"Expected 2280 rows, got {row_count}"
        print("Row count check: PASSED")

        # 2. Check columns exist
        result = conn.execute(
            text("""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_name = 'tcs_fee_records'
            ORDER BY ordinal_position
        """)
        )
        cols = result.fetchall()
        print(f"\nColumns found: {len(cols)}")
        for col in cols:
            print(f"  {col[0]:<35} {col[1]}")

        # 3. Check target variable distribution
        result = conn.execute(
            text("""
            SELECT defaulted,
                   COUNT(*) AS count,
                   ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS pct
            FROM tcs_fee_records
            GROUP BY defaulted
            ORDER BY defaulted
        """)
        )
        print("\nTarget variable distribution:")
        for row in result:
            label = "Full Paid" if row[0] == 0 else "Defaulted"
            print(f"  {label}: {row[1]} records ({row[2]}%)")

        # 4. Check missing values for key columns
        print("\nMissing value check:")
        cols_to_check = [
            "discount_type",
            "first_payment_date",
            "days_to_first_payment",
            "final_payment_date",
            "family_code",
        ]
        for col in cols_to_check:
            result = conn.execute(
                text(f"SELECT COUNT(*) FROM tcs_fee_records WHERE {col} IS NULL")
            )
            nulls = result.scalar()
            pct = round(nulls / row_count * 100, 2)
            print(f"  {col:<35} {nulls} missing ({pct}%)")

        # 5. Check the summary view loaded
        result = conn.execute(text("SELECT COUNT(*) FROM default_summary"))
        view_rows = result.scalar()
        print(f"\nSummary view rows: {view_rows}")
        print("View check: PASSED")

    print("\n" + "=" * 60)
    print("VALIDATION COMPLETE — Database is ready!")
    print("=" * 60)


if __name__ == "__main__":
    validate_database()
