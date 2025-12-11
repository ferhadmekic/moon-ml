import numpy as np
import pandas as pd
import string
import random
import time

# -----------------------------
# CONFIG
# -----------------------------
TOTAL_ROWS = 12_000_000
INIT_FILL = 10_000_000
BATCH_SIZE = 3000
ITERATIONS = 100

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------

def random_string(min_len=3, max_len=15):
    length = np.random.randint(min_len, max_len + 1)
    return ''.join(random.choices(string.ascii_letters, k=length))

def df_from_random_lists(rand_lists):
    """
    Convert a list of rows into a NumPy array of dtype=object
    so we can hold strings + floats together.
    """
    return np.asarray(rand_lists, dtype=object)

def generate_random_lists():
    """Generate BATCH_SIZE lists of random rows including 2 string cols + 22 floats."""
    result = []
    for i in range(BATCH_SIZE):
        # Two random strings (3–8 chars each)
        s1 = ''.join(random.choices(string.ascii_letters, k=np.random.randint(3, 9)))
        s2 = ''.join(random.choices(string.ascii_letters, k=np.random.randint(3, 9)))

        # 22 random floats
        floats = list(np.random.randn(22))

        # Final row: s1, s2, then floats
        row = [s1, s2] + floats
        result.append(row)
    return result

def generate_random_rows(n_rows):
    """Generate n_rows of random rows with 2 string cols + 22 floats, return DataFrame."""
    # Pre-generate string columns efficiently
    s1 = [''.join(random.choices(string.ascii_letters, k=np.random.randint(3, 9))) for _ in range(n_rows)]
    s2 = [''.join(random.choices(string.ascii_letters, k=np.random.randint(3, 9))) for _ in range(n_rows)]

    # Generate floats in bulk
    floats = np.random.randn(n_rows, 22)

    # Build DataFrame
    data = pd.DataFrame({
        "s1": s1,
        "s2": s2,
        **{f"f{i}": floats[:, i - 1] for i in range(1, 23)}
    })

    print(f"Data shape: {data.shape}, dtypes:\n{data.dtypes}")
    return data

# -----------------------------
# CREATE EMPTY DF
# -----------------------------

# Define column names
# columns = (
#     ["ts1", "ts2", "s1", "s2"]
#     + [f"f{i}" for i in range(1, 21)]
# )

# Preallocate an empty DataFrame with correct dtypes
df = pd.DataFrame({
    # "ts1": pd.Series([pd.NaT] * TOTAL_ROWS, dtype="datetime64[ns]"),
    # "ts2": pd.Series([pd.NaT] * TOTAL_ROWS, dtype="datetime64[ns]"),
    "s1": pd.Series([""] * TOTAL_ROWS, dtype="object"),
    "s2": pd.Series([""] * TOTAL_ROWS, dtype="object"),
    **{f"f{i}": pd.Series([0.0] * TOTAL_ROWS, dtype="float64") for i in range(1, 21)}
})

# -----------------------------
# FILL FIRST 10M ROWS
# -----------------------------
print("Filling first 10M rows...")
initial_data = generate_random_rows(INIT_FILL)
df.iloc[:INIT_FILL, :] = initial_data
filled_rows = INIT_FILL

print(f"Initial fill complete. Filled rows: {filled_rows}")

# -----------------------------
# LOOP
# -----------------------------
times = []
for i in range(ITERATIONS):
    rlists = generate_random_lists()

    start = time.perf_counter()

    batch_data = df_from_random_lists(rlists)

    for col_idx, col_name in enumerate(df.columns):
        df[col_name].values[filled_rows:filled_rows + BATCH_SIZE] = batch_data[:, col_idx]

    filled_rows += BATCH_SIZE

    # Zero-copy view of filled data
    df_filled_view = df.iloc[:filled_rows]

    elapsed_ms = (time.perf_counter() - start) * 1000
    times.append(elapsed_ms)
    print(
        f"Iteration {i+1:03d}: {elapsed_ms:.2f} ms | Filled rows: {len(df_filled_view)}"
    )
    
print('time_mean=%.3f, time_std=%.3f, time_median=%.3f'%(np.mean(times), np.std(times), np.median(times)))
