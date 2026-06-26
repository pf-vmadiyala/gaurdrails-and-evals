from langchain_core.tools import tool

@tool
def get_account_balance() -> str:
    """Get customer account balance"""
    return "Your balance is $10,000"

@tool
def get_stock_price(ticker: str) -> str:
    """Get stock price"""
    return f"{ticker} is trading at $100"

tools = [get_account_balance, get_stock_price]
