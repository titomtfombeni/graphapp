"""Synthetic transaction / AML-typology generators for testing and demos.

Pure functions only - callers decide whether/where to persist the result.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def simulate_transactions(num_transactions: int = 1000) -> pd.DataFrame:
    """A simple, single-typology synthetic transaction feed."""
    start_date = datetime(2022, 1, 1)

    days = np.random.randint(1, 31, num_transactions)
    accounts = np.random.randint(1000, 10000, num_transactions)
    amounts = np.round(np.random.uniform(100, 10000, num_transactions), 2)
    dates = np.array(
        [start_date + timedelta(days=int(day)) for day in days], dtype="datetime64[D]"
    )

    return pd.DataFrame({"Date": dates, "Account": accounts, "Amount": amounts})


def generate_synthetic_transactions(
    start_date: datetime, end_date: datetime, num_transactions: int
) -> pd.DataFrame:
    """Baseline synthetic transactions before any typology is layered in."""
    transaction_dates = np.random.choice(pd.date_range(start_date, end_date), num_transactions)
    sender_accounts = np.random.randint(1000, 9999, num_transactions)
    receiver_accounts = np.random.randint(1000, 9999, num_transactions)
    transaction_amounts = np.round(np.random.uniform(100, 100000, num_transactions), 2)

    return pd.DataFrame(
        {
            "TransactionDate": transaction_dates,
            "SenderAccount": sender_accounts,
            "ReceiverAccount": receiver_accounts,
            "TransactionAmount": transaction_amounts,
        }
    )


def add_structuring_typology(
    data: pd.DataFrame, fraction: float = 0.1, max_transactions: int = 10
) -> pd.DataFrame:
    """Split a sample of transactions into several smaller ones (structuring)."""
    sample = data.sample(frac=fraction)
    num_splits = np.random.randint(2, max_transactions, len(sample))
    split_amounts = sample["TransactionAmount"] / num_splits

    structured = pd.DataFrame(
        {
            "TransactionDate": np.repeat(sample["TransactionDate"], num_splits),
            "SenderAccount": np.repeat(sample["SenderAccount"], num_splits),
            "ReceiverAccount": np.repeat(sample["ReceiverAccount"], num_splits),
            "TransactionAmount": split_amounts.repeat(num_splits),
        }
    )
    return pd.concat([data, structured], ignore_index=True)


def add_layering_typology(data: pd.DataFrame, fraction: float = 0.1) -> pd.DataFrame:
    """Route a sample of transactions through several new counterparties (layering)."""
    sample = data.sample(frac=fraction)
    num_hops = np.random.randint(2, 5, len(sample))
    total_hops = int(np.sum(num_hops))

    layered = pd.DataFrame(
        {
            "TransactionDate": np.repeat(sample["TransactionDate"], num_hops),
            "SenderAccount": np.repeat(sample["SenderAccount"], num_hops),
            "ReceiverAccount": np.random.randint(1000, 9999, total_hops),
            "TransactionAmount": np.round(np.random.uniform(100, 10000, total_hops), 2),
        }
    )
    return pd.concat([data, layered], ignore_index=True)


def add_suspicious_amount_typology(data: pd.DataFrame, fraction: float = 0.1) -> pd.DataFrame:
    """Duplicate a sample of transactions with an inflated amount."""
    sample = data.sample(frac=fraction).copy()
    sample["TransactionAmount"] = sample["TransactionAmount"] * 1.5
    return pd.concat([data, sample], ignore_index=True)


def generate_aml_dataset(
    start_date: datetime, end_date: datetime, num_transactions: int
) -> pd.DataFrame:
    """Baseline transactions with structuring and layering typologies layered in."""
    data = generate_synthetic_transactions(start_date, end_date, num_transactions)
    data = add_structuring_typology(data)
    data = add_layering_typology(data)
    return data
