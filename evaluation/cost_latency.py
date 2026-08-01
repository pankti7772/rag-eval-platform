# Pricing table: $ per 1M tokens (input_price, output_price)
# Prices as of mid-2026 / benchmark planning estimates
PRICING = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-haiku-4.5": (1.00, 5.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "mock-demo-llm": (0.00, 0.00),
}


def compute_cost(llm_name: str, tokens_in: int, tokens_out: int) -> float:
    """
    Compute estimated cost in USD based on input and output token counts.
    Returns value rounded to 6 decimal places.
    """
    price_in, price_out = PRICING.get(llm_name, (0.10, 0.40))
    cost = (tokens_in / 1_000_000.0 * price_in) + (
        tokens_out / 1_000_000.0 * price_out
    )
    return round(cost, 6)


def get_pricing_table() -> dict:
    """Return dictionary of model pricing per 1M tokens."""
    return PRICING
