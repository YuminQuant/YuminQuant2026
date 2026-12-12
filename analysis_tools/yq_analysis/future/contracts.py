import pandas as pd


def futures_products(symbols: pd.Index) -> pd.Index:
    """Map contract symbols to product codes using the backtest convention."""
    head = symbols.str.split(".", n=1).str[0]
    letters = head.str.extract(r"^([A-Za-z]+)", expand=False)
    return letters.where(letters.notna(), head).str.upper()
