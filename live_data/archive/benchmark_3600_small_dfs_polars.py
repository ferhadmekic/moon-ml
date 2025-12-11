import polars as pl
from datetime import datetime, timedelta
import numpy as np
import random
import string
import time

# Settings
NUM_FRAMES = 3600
NUM_COLS = 22
MIN_ROWS = 2900
MAX_ROWS = 3100

# Column names
COLUMNS = [f"col_{i}" for i in range(NUM_COLS)]

has_strings = False

# Column types:
#  0: timestamp
#  1: timestamp
#  2: random string (if has_strings == True)
#  3: random string (if has_strings == True)
#  4-21: floats

TS_COLS = [0, 1]
STR_COLS = [2, 3] if has_strings else []
FLOAT_COLS = list(range(4 if has_strings else 2, NUM_COLS))

def get_type(c_idx):
    if c_idx in TS_COLS:
        return pl.Datetime("ns")
    elif c_idx in STR_COLS:
        return pl.Utf8
    elif c_idx in FLOAT_COLS:
        return pl.Float64 ### pl.Int64
    else:
        assert False

schema = {c: get_type(c_idx) for (c_idx, c) in enumerate(COLUMNS)}

def random_string():
    """Generate a random string of length 3-15."""
    length = random.randint(3, 15)
    return ''.join(random.choices(string.ascii_letters, k=length))


def create_random_df():
    """Create a single random DataFrame."""
    n_rows = random.randint(MIN_ROWS, MAX_ROWS)

    # Pre-generate data
    data = {}
    # Two timestamps: random within a range
    now = datetime.now()
    data[COLUMNS[0]] = pl.datetime_range(start=now, end=now + timedelta(milliseconds=n_rows - 1), interval="1ms", time_unit="ms", eager=True)
    data[COLUMNS[1]] = pl.datetime_range(start=now, end=now + timedelta(milliseconds=n_rows - 1), interval="1ms", time_unit="ms", eager=True)
    if has_strings:
        # Two random strings
        data[COLUMNS[2]] = [random_string() for _ in range(n_rows)]
        data[COLUMNS[3]] = [random_string() for _ in range(n_rows)]
    # Remaining floats
    for col in FLOAT_COLS:
        data[COLUMNS[col]] = np.random.rand(n_rows) * 100

    return pl.DataFrame(data, schema=schema)


# 1. Generate 3600 small data frames
print("Generating data frames...")
frames = [create_random_df() for _ in range(NUM_FRAMES)]
print("Data frame generation complete.")

# 2. Concatenate repeatedly and time it
print("\nStarting concatenation benchmark...\n")
times = []
for i in range(100):
    target = 3500 + i
    if target > NUM_FRAMES:
        break

    start = time.perf_counter()
    big_df = pl.concat(frames[:target], how="vertical", rechunk=True)
    elapsed_ms = (time.perf_counter() - start) * 1000
    times.append(elapsed_ms)

    print(f"[{i + 1:03}] Concatenated {target} frames "
          f"({len(big_df):,} rows) in {elapsed_ms:.2f} ms")

    time.sleep(1)
    
print('time_mean=%.3f, time_std=%.3f, time_median=%.3f'%(np.mean(times), np.std(times), np.median(times)))
