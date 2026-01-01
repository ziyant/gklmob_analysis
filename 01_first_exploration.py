import polars as pl
import pandas as pd

print("Libraries loaded successfully!")
print("\nYour setup is ready for GKLMOB analysis.")
print("\nNext steps:")
print("1. Download your first month of data from GKLMOB")
print("2. Place the .parquet file in this folder")
print("3. Run the exploration code")

# Example: When you have data, uncomment these lines:
df = pl.read_parquet("raw-data/vehicle_positions_2025/vehicle_positions_202511.parquet")
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {df.columns}")
print(df.head())