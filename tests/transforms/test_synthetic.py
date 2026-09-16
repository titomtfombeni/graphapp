from datetime import datetime

from src.transforms import synthetic


def test_simulate_transactions_shape():
    df = synthetic.simulate_transactions(50)
    assert len(df) == 50
    assert list(df.columns) == ["Date", "Account", "Amount"]


def test_generate_synthetic_transactions_shape():
    df = synthetic.generate_synthetic_transactions(datetime(2023, 1, 1), datetime(2023, 1, 31), 40)
    assert len(df) == 40
    assert set(df.columns) == {
        "TransactionDate", "SenderAccount", "ReceiverAccount", "TransactionAmount",
    }


def test_add_structuring_typology_adds_rows():
    base = synthetic.generate_synthetic_transactions(
        datetime(2023, 1, 1), datetime(2023, 1, 31), 20
    )
    structured = synthetic.add_structuring_typology(base, fraction=0.5)
    assert len(structured) > len(base)


def test_add_layering_typology_adds_rows():
    base = synthetic.generate_synthetic_transactions(
        datetime(2023, 1, 1), datetime(2023, 1, 31), 20
    )
    layered = synthetic.add_layering_typology(base, fraction=0.5)
    assert len(layered) > len(base)


def test_add_suspicious_amount_typology_inflates_amount():
    base = synthetic.generate_synthetic_transactions(
        datetime(2023, 1, 1), datetime(2023, 1, 31), 10
    )
    flagged = synthetic.add_suspicious_amount_typology(base, fraction=1.0)
    assert len(flagged) == 2 * len(base)


def test_generate_aml_dataset_has_no_file_side_effect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = synthetic.generate_aml_dataset(datetime(2023, 1, 1), datetime(2023, 1, 31), 20)
    assert len(df) >= 20
    assert list(tmp_path.iterdir()) == []
