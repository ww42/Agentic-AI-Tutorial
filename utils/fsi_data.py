"""
Simulated Financial Services data for tutorial examples.

This module provides mock data generators and sample datasets so that
tutorial examples can run without requiring live market data feeds or
paid API subscriptions.
"""

import random
from datetime import datetime, timedelta


# ---------------------------------------------------------------------------
# Sample portfolio holdings
# ---------------------------------------------------------------------------

SAMPLE_PORTFOLIO = {
    "portfolio_id": "PF-2024-001",
    "owner": "Acme Capital Management",
    "as_of_date": "2025-12-31",
    "holdings": [
        {"ticker": "AAPL", "name": "Apple Inc.", "shares": 500, "avg_cost": 178.50, "sector": "Technology"},
        {"ticker": "JPM", "name": "JPMorgan Chase & Co.", "shares": 300, "avg_cost": 155.20, "sector": "Financials"},
        {"ticker": "JNJ", "name": "Johnson & Johnson", "shares": 200, "avg_cost": 160.00, "sector": "Healthcare"},
        {"ticker": "XOM", "name": "Exxon Mobil Corp.", "shares": 400, "avg_cost": 105.75, "sector": "Energy"},
        {"ticker": "MSFT", "name": "Microsoft Corp.", "shares": 350, "avg_cost": 380.00, "sector": "Technology"},
        {"ticker": "BRK.B", "name": "Berkshire Hathaway B", "shares": 150, "avg_cost": 365.00, "sector": "Financials"},
        {"ticker": "PG", "name": "Procter & Gamble Co.", "shares": 250, "avg_cost": 155.30, "sector": "Consumer Staples"},
        {"ticker": "V", "name": "Visa Inc.", "shares": 180, "avg_cost": 270.00, "sector": "Financials"},
    ],
}

# ---------------------------------------------------------------------------
# Sample transactions for AML / fraud-detection scenarios
# ---------------------------------------------------------------------------

SAMPLE_TRANSACTIONS = [
    {"tx_id": "TX-001", "date": "2025-12-01", "account": "ACC-1001", "type": "wire_transfer", "amount": 9_950.00, "currency": "USD", "counterparty": "Overseas Trading LLC", "country": "KY", "flagged": False},
    {"tx_id": "TX-002", "date": "2025-12-01", "account": "ACC-1001", "type": "wire_transfer", "amount": 9_900.00, "currency": "USD", "counterparty": "Overseas Trading LLC", "country": "KY", "flagged": False},
    {"tx_id": "TX-003", "date": "2025-12-02", "account": "ACC-1001", "type": "wire_transfer", "amount": 9_800.00, "currency": "USD", "counterparty": "Global Imports Co.", "country": "KY", "flagged": False},
    {"tx_id": "TX-004", "date": "2025-12-03", "account": "ACC-2002", "type": "ach_transfer", "amount": 150_000.00, "currency": "USD", "counterparty": "Smith Holdings", "country": "US", "flagged": False},
    {"tx_id": "TX-005", "date": "2025-12-05", "account": "ACC-3003", "type": "wire_transfer", "amount": 500_000.00, "currency": "USD", "counterparty": "Pharma Research AG", "country": "CH", "flagged": False},
    {"tx_id": "TX-006", "date": "2025-12-05", "account": "ACC-1001", "type": "cash_deposit", "amount": 14_500.00, "currency": "USD", "counterparty": "N/A", "country": "US", "flagged": False},
    {"tx_id": "TX-007", "date": "2025-12-06", "account": "ACC-4004", "type": "wire_transfer", "amount": 2_000_000.00, "currency": "USD", "counterparty": "Energy Futures Ltd.", "country": "GB", "flagged": False},
    {"tx_id": "TX-008", "date": "2025-12-07", "account": "ACC-1001", "type": "wire_transfer", "amount": 9_700.00, "currency": "USD", "counterparty": "Overseas Trading LLC", "country": "KY", "flagged": False},
]

# ---------------------------------------------------------------------------
# Sample loan applications for credit-underwriting scenarios
# ---------------------------------------------------------------------------

SAMPLE_LOAN_APPLICATIONS = [
    {
        "app_id": "LA-2025-001",
        "applicant": "Jane Martinez",
        "loan_type": "commercial_real_estate",
        "amount_requested": 2_500_000,
        "annual_revenue": 8_500_000,
        "credit_score": 742,
        "debt_to_income": 0.32,
        "years_in_business": 12,
        "collateral_value": 3_200_000,
        "industry": "Hospitality",
    },
    {
        "app_id": "LA-2025-002",
        "applicant": "Chen Wei Technologies",
        "loan_type": "equipment_financing",
        "amount_requested": 750_000,
        "annual_revenue": 3_200_000,
        "credit_score": 698,
        "debt_to_income": 0.45,
        "years_in_business": 4,
        "collateral_value": 800_000,
        "industry": "Manufacturing",
    },
    {
        "app_id": "LA-2025-003",
        "applicant": "GreenLeaf Organics",
        "loan_type": "working_capital",
        "amount_requested": 350_000,
        "annual_revenue": 1_100_000,
        "credit_score": 621,
        "debt_to_income": 0.58,
        "years_in_business": 2,
        "collateral_value": 150_000,
        "industry": "Agriculture",
    },
]

# ---------------------------------------------------------------------------
# Mock market-data functions (simulate real API calls)
# ---------------------------------------------------------------------------

_MOCK_PRICES = {
    "AAPL": 242.50, "JPM": 210.30, "JNJ": 158.75, "XOM": 118.40,
    "MSFT": 445.60, "BRK.B": 420.10, "PG": 168.90, "V": 305.20,
    "GOOGL": 192.40, "AMZN": 228.15, "META": 620.30, "NVDA": 142.80,
    "SPY": 605.00, "QQQ": 530.40, "IWM": 225.60,
}


def get_stock_price(ticker: str) -> dict:
    """Return a simulated current stock price for the given ticker."""
    price = _MOCK_PRICES.get(ticker.upper())
    if price is None:
        price = round(random.uniform(20, 500), 2)
    change_pct = round(random.uniform(-3.0, 3.0), 2)
    return {
        "ticker": ticker.upper(),
        "price": price,
        "change_pct": change_pct,
        "currency": "USD",
        "timestamp": datetime.utcnow().isoformat(),
    }


def get_price_history(ticker: str, days: int = 30) -> list[dict]:
    """Return simulated daily price history for the given ticker."""
    base = _MOCK_PRICES.get(ticker.upper(), 100.0)
    history = []
    for i in range(days, 0, -1):
        date = (datetime.utcnow() - timedelta(days=i)).strftime("%Y-%m-%d")
        noise = random.gauss(0, base * 0.015)
        close = round(base + noise, 2)
        history.append({"date": date, "close": close, "volume": random.randint(1_000_000, 50_000_000)})
    return history


def get_exchange_rate(currency_from: str, currency_to: str) -> dict:
    """Return a simulated exchange rate."""
    rates = {
        ("USD", "EUR"): 0.92, ("USD", "GBP"): 0.79, ("USD", "JPY"): 149.50,
        ("USD", "CHF"): 0.88, ("EUR", "USD"): 1.09, ("GBP", "USD"): 1.27,
    }
    pair = (currency_from.upper(), currency_to.upper())
    rate = rates.get(pair, round(random.uniform(0.5, 150), 4))
    return {
        "from": currency_from.upper(),
        "to": currency_to.upper(),
        "rate": rate,
        "timestamp": datetime.utcnow().isoformat(),
    }


def calculate_portfolio_metrics(holdings: list[dict]) -> dict:
    """Calculate basic portfolio metrics from a list of holdings."""
    total_value = 0.0
    total_cost = 0.0
    sector_allocation = {}

    for h in holdings:
        price_info = get_stock_price(h["ticker"])
        market_value = price_info["price"] * h["shares"]
        cost_basis = h["avg_cost"] * h["shares"]
        total_value += market_value
        total_cost += cost_basis
        sector = h.get("sector", "Unknown")
        sector_allocation[sector] = sector_allocation.get(sector, 0) + market_value

    # Normalize sector weights
    for sector in sector_allocation:
        sector_allocation[sector] = round(sector_allocation[sector] / total_value * 100, 2)

    return {
        "total_market_value": round(total_value, 2),
        "total_cost_basis": round(total_cost, 2),
        "total_gain_loss": round(total_value - total_cost, 2),
        "total_return_pct": round((total_value - total_cost) / total_cost * 100, 2),
        "sector_allocation_pct": sector_allocation,
    }
