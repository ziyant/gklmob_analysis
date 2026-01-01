"""
GKLMOB Bus Data - Initial Exploration Script
November 2025 Data Analysis

This script performs initial exploration of Rapid KL bus position data
to understand the dataset structure and identify initial insights.
"""

import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("="*70)
print("GKLMOB DATA EXPLORATION - NOVEMBER 2025")
print("="*70)

# ============================================================================
# STEP 1: LOAD THE DATA
# ============================================================================
print("\n[STEP 1] Loading data...")

# File path structure: raw-data/vehicle_positions_2025/your_file.parquet
# Update the filename to match your actual November 2025 file
file_path = "raw-data/vehicle_positions_2025/vehicle_positions_202511.parquet"

try:
    df = pl.read_parquet(file_path)
    print(f"✓ Data loaded successfully!")
    print(f"  File: {file_path}")
    print(f"  File size: {df.estimated_size('mb'):.2f} MB in memory")
except FileNotFoundError:
    print(f"✗ File not found: {file_path}")
    print("\n  Please check:")
    print("  1. The file exists in: raw-data/vehicle_positions_2025/")
    print("  2. The filename is correct (update line 29 if needed)")
    print("  3. You're running this script from the project root folder")
    exit()
except Exception as e:
    print(f"✗ Error loading file: {e}")
    exit()

# ============================================================================
# STEP 2: BASIC DATASET INFORMATION
# ============================================================================
print("\n[STEP 2] Dataset Overview")
print("-" * 70)

print(f"Total rows (GPS pings): {df.shape[0]:,}")
print(f"Total columns: {df.shape[1]}")
print(f"\nColumn names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

# ============================================================================
# STEP 3: DISPLAY SAMPLE DATA
# ============================================================================
print("\n[STEP 3] First 5 Records")
print("-" * 70)
print(df.head())

print("\n[STEP 4] Data Types and Missing Values")
print("-" * 70)
# Convert to pandas for easier display
df_info = pd.DataFrame({
    'Column': df.columns,
    'Data Type': [str(dtype) for dtype in df.dtypes],
    'Non-Null Count': [df[col].count() for col in df.columns],
    'Null Count': [df[col].null_count() for col in df.columns],
    'Null %': [f"{(df[col].null_count() / len(df) * 100):.2f}%" for col in df.columns]
})
print(df_info.to_string(index=False))

# ============================================================================
# STEP 5: KEY METRICS
# ============================================================================
print("\n[STEP 5] Key Operational Metrics")
print("-" * 70)

# Count unique entities
unique_vehicles = df.select(pl.col('vehicle_id')).n_unique() if 'vehicle_id' in df.columns else 'N/A'
unique_routes = df.select(pl.col('route_id')).n_unique() if 'route_id' in df.columns else 'N/A'
unique_trips = df.select(pl.col('trip_id')).n_unique() if 'trip_id' in df.columns else 'N/A'

print(f"Unique vehicles tracked: {unique_vehicles:,}")
print(f"Unique routes: {unique_routes:,}")
print(f"Unique trips: {unique_trips:,}")

# Time range
if 'timestamp' in df.columns:
    time_col = 'timestamp'
elif 'datetime' in df.columns:
    time_col = 'datetime'
else:
    time_col = None

if time_col:
    min_time = df.select(pl.col(time_col).min())[0, 0]
    max_time = df.select(pl.col(time_col).max())[0, 0]
    print(f"\nData collection period:")
    print(f"  Start: {min_time}")
    print(f"  End:   {max_time}")
    
    # Calculate days covered
    time_range = max_time - min_time
    print(f"  Duration: {time_range}")

# Geographic bounds
if 'latitude' in df.columns and 'longitude' in df.columns:
    print(f"\nGeographic coverage:")
    lat_min = df.select(pl.col('latitude').min())[0, 0]
    lat_max = df.select(pl.col('latitude').max())[0, 0]
    lon_min = df.select(pl.col('longitude').min())[0, 0]
    lon_max = df.select(pl.col('longitude').max())[0, 0]
    print(f"  Latitude range:  {lat_min:.4f} to {lat_max:.4f}")
    print(f"  Longitude range: {lon_min:.4f} to {lon_max:.4f}")
    print(f"  Center point: ({(lat_min+lat_max)/2:.4f}, {(lon_min+lon_max)/2:.4f})")

# Speed statistics
if 'speed' in df.columns:
    speed_stats = df.select([
        pl.col('speed').mean().alias('mean'),
        pl.col('speed').median().alias('median'),
        pl.col('speed').std().alias('std'),
        pl.col('speed').min().alias('min'),
        pl.col('speed').max().alias('max')
    ])
    print(f"\nSpeed statistics (likely in km/h):")
    print(f"  Mean: {speed_stats['mean'][0]:.2f}")
    print(f"  Median: {speed_stats['median'][0]:.2f}")
    print(f"  Std Dev: {speed_stats['std'][0]:.2f}")
    print(f"  Range: {speed_stats['min'][0]:.2f} to {speed_stats['max'][0]:.2f}")

# ============================================================================
# STEP 6: TOP ROUTES BY ACTIVITY
# ============================================================================
print("\n[STEP 6] Top 10 Most Active Routes")
print("-" * 70)

if 'route_id' in df.columns:
    top_routes = (
        df.group_by('route_id')
        .agg([
            pl.count().alias('pings'),
            pl.col('vehicle_id').n_unique().alias('vehicles') if 'vehicle_id' in df.columns else pl.lit(0).alias('vehicles')
        ])
        .sort('pings', descending=True)
        .head(10)
    )
    print(top_routes)

# ============================================================================
# STEP 7: TEMPORAL PATTERNS
# ============================================================================
print("\n[STEP 7] Temporal Analysis")
print("-" * 70)

if time_col:
    # Extract hour from timestamp
    df_temporal = df.with_columns([
        pl.col(time_col).dt.hour().alias('hour'),
        pl.col(time_col).dt.weekday().alias('weekday')
    ])
    
    # Activity by hour
    hourly_activity = (
        df_temporal.group_by('hour')
        .agg(pl.count().alias('pings'))
        .sort('hour')
    )
    
    print("\nActivity by Hour of Day:")
    print(hourly_activity)
    
    # Peak hours
    peak_hour = hourly_activity.sort('pings', descending=True).head(1)
    print(f"\nPeak hour: {peak_hour['hour'][0]}:00 with {peak_hour['pings'][0]:,} GPS pings")

# ============================================================================
# STEP 8: DATA QUALITY CHECKS
# ============================================================================
print("\n[STEP 8] Data Quality Assessment")
print("-" * 70)

quality_issues = []

# Check for invalid coordinates
if 'latitude' in df.columns and 'longitude' in df.columns:
    invalid_coords = df.filter(
        (pl.col('latitude') < -90) | (pl.col('latitude') > 90) |
        (pl.col('longitude') < -180) | (pl.col('longitude') > 180)
    ).height
    
    if invalid_coords > 0:
        quality_issues.append(f"Invalid coordinates: {invalid_coords:,} records")
    else:
        print("✓ All coordinates are valid")

# Check for negative speeds
if 'speed' in df.columns:
    negative_speeds = df.filter(pl.col('speed') < 0).height
    if negative_speeds > 0:
        quality_issues.append(f"Negative speeds: {negative_speeds:,} records")
    else:
        print("✓ No negative speeds detected")

# Check for unrealistic speeds (>120 km/h for buses)
if 'speed' in df.columns:
    high_speeds = df.filter(pl.col('speed') > 120).height
    if high_speeds > 0:
        quality_issues.append(f"Unrealistic speeds (>120 km/h): {high_speeds:,} records ({high_speeds/len(df)*100:.2f}%)")
    else:
        print("✓ All speeds are realistic")

# Check for duplicate records
duplicates = df.height - df.unique().height
if duplicates > 0:
    quality_issues.append(f"Duplicate records: {duplicates:,}")
else:
    print("✓ No duplicate records")

if quality_issues:
    print("\n⚠ Data quality issues found:")
    for issue in quality_issues:
        print(f"  • {issue}")

# ============================================================================
# STEP 9: SUMMARY AND NEXT STEPS
# ============================================================================
print("\n" + "="*70)
print("EXPLORATION SUMMARY")
print("="*70)

print(f"""
✓ Dataset successfully loaded and explored
✓ {df.shape[0]:,} GPS pings from {unique_vehicles} vehicles
✓ {unique_routes} routes tracked across November 2025

RECOMMENDED NEXT ANALYSES:
1. Headway Analysis - Identify routes with irregular service
2. Punctuality Analysis - Compare actual vs scheduled arrivals
3. Speed Analysis - Detect congestion hotspots
4. Coverage Mapping - Visualize service distribution
5. Peak vs Off-Peak Comparison - Service quality variations

FILES GENERATED:
• This console output (save for reference)

NEXT SCRIPT TO RUN:
• 02_route_performance_analysis.py (I'll create this next)
""")

print("="*70)
print("Exploration complete! Share these results and let me know which")
print("analysis you'd like to dive into first.")
print("="*70)