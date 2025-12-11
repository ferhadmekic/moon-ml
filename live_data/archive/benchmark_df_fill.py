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

def generate_random_lists():
    result = []
    for i in range(BATCH_SIZE):
        # random_int1 = np.random.randint(1_600_000_000, 1_700_000_000)
        # random_int2 = np.random.randint(1_600_000_000, 1_700_000_000)
        # l =  [random_int1, random_int2] + list(np.random.randn(20))
        l = list(np.random.randn(22))
        result.append(l)

    return result

def df_from_random_lists(rand_lists):
    return np.asarray(rand_lists, dtype=np.float64)

    # arr = np.asarray(rand_lists, dtype=np.float64)
    # return pd.DataFrame(arr, columns=columns)

def generate_random_rows(n_rows):
    """Generate n_rows of random data matching schema, returns a DataFrame."""
    # timestamps1 = pd.to_datetime(
    #     np.random.randint(1_600_000_000, 1_700_000_000, size=n_rows), unit='s'
    # )
    # timestamps2 = pd.to_datetime(
    #     np.random.randint(1_600_000_000, 1_700_000_000, size=n_rows), unit='s'
    # )
    # str1 = [random_string() for _ in range(n_rows)]
    # str2 = [random_string() for _ in range(n_rows)]
    floats = np.random.randn(n_rows, 22)

    data = pd.DataFrame({
        # "ts1": timestamps1,
        # "ts2": timestamps2,
        # "s1": str1,
        # "s2": str2,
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
    "ts1": pd.Series([pd.NaT] * TOTAL_ROWS, dtype="datetime64[ns]"),
    "ts2": pd.Series([pd.NaT] * TOTAL_ROWS, dtype="datetime64[ns]"),
    # "s1": pd.Series([""] * TOTAL_ROWS, dtype="object"),
    # "s2": pd.Series([""] * TOTAL_ROWS, dtype="object"),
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
