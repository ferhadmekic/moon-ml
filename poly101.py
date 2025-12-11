from datetime import datetime, timezone

from polygon import RESTClient

API_KEY = "TBA"  # Replace with your actual key
client = RESTClient(API_KEY)

symbol = "MSFT"
date = "2025-03-31"

# Define start and end in UTC
start_time = datetime(2025, 3, 31, 19, 57, 0, tzinfo=timezone.utc)
end_time   = datetime(2025, 3, 31, 19, 58, 0, tzinfo=timezone.utc)

# Convert to nanoseconds since epoch
start_ns = int(start_time.timestamp() * 1e9)
end_ns = int(end_time.timestamp() * 1e9)


# Query trades with timestamp filters only
trades = client.list_trades(symbol, timestamp_gte=start_ns, timestamp_lt=end_ns)

for trade in trades:
    print(trade)

# --- Get Quotes ---
print("\nQUOTES:")
quotes = client.list_quotes(symbol, timestamp_gte=start_ns, timestamp_lt=end_ns, limit=1000)
for quote in quotes:
    ts = datetime.fromtimestamp(quote.participant_timestamp / 1e9, tz=timezone.utc)
    time_str = ts.strftime("%H%M%S.%f")[:-3]  # Trim to microseconds
    print(f"{time_str} {quote.bid_size}, {quote.bid_price}, {quote.ask_price}, {quote.ask_size}")
