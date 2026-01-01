"""
GKLMOB Headway Reliability Analysis
November 2025 - Rapid KL Bus System

This script analyzes bus headway regularity to identify routes with
unreliable service that frustrate passengers and reduce ridership.

KEY CONCEPT: Headway = time between consecutive buses on the same route
- Low headway variance = predictable service
- High headway variance = unpredictable waits, bus bunching
"""

import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Visualization settings
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

print("="*80)
print("HEADWAY RELIABILITY ANALYSIS - RAPID KL BUSES")
print("November 2025")
print("="*80)

# ============================================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================================
print("\n[STEP 1] Loading data...")

file_path = "raw-data/vehicle_positions_2025/vehicle_positions_202511.parquet"

# Load and convert data types
df = pl.read_parquet(file_path).with_columns([
    pl.from_epoch(pl.col("timestamp").cast(pl.Int64), time_unit="s").alias("timestamp"),
    pl.col("latitude").cast(pl.Float64),
    pl.col("longitude").cast(pl.Float64),
    pl.col("speed").cast(pl.Float64),
    pl.col("route_id"),
    pl.col("vehicle_id"),
    pl.col("trip_id")
])

print(f"✓ Loaded {df.shape[0]:,} GPS records")

# Add time components for analysis
df = df.with_columns([
    pl.col('timestamp').dt.hour().alias('hour'),
    pl.col('timestamp').dt.weekday().alias('weekday'),
    pl.col('timestamp').dt.date().alias('date')
])

# ============================================================================
# STEP 2: DEFINE VIRTUAL STOPS (SPATIAL CLUSTERING)
# ============================================================================
print("\n[STEP 2] Creating virtual stops for headway calculation...")

"""
METHODOLOGY:
Since we don't have actual stop locations, we create "virtual stops" by:
1. Dividing each route into geographic segments (grid cells)
2. When a bus passes through a cell, it's like passing a "virtual stop"
3. Calculate headway as time between consecutive buses in same cell

Grid size: 0.002 degrees (~220 meters) - roughly one bus stop spacing
"""

# Create spatial grid for virtual stops
GRID_SIZE = 0.002  # degrees (approximately 220 meters)

df = df.with_columns([
    (pl.col('latitude') / GRID_SIZE).floor().alias('lat_grid'),
    (pl.col('longitude') / GRID_SIZE).floor().alias('lon_grid')
])

# Create virtual stop ID
df = df.with_columns([
    (pl.col('route_id').cast(pl.Utf8) + "_" + 
     pl.col('lat_grid').cast(pl.Utf8) + "_" + 
     pl.col('lon_grid').cast(pl.Utf8)).alias('virtual_stop_id')
])

print(f"✓ Created {df.select('virtual_stop_id').n_unique():,} virtual stops")

# ============================================================================
# STEP 3: CALCULATE HEADWAYS
# ============================================================================
print("\n[STEP 3] Calculating headways...")

"""
HEADWAY CALCULATION:
For each virtual stop:
1. Sort all vehicle passages by time
2. Calculate time difference between consecutive vehicles
3. This time difference = headway (passenger waiting time indicator)
"""

# Sort by virtual stop and timestamp
df_sorted = df.sort(['virtual_stop_id', 'timestamp'])

# Calculate headway (time since previous bus at this stop)
df_headway = df_sorted.with_columns([
    pl.col('timestamp')
    .diff()
    .over('virtual_stop_id')
    .dt.total_minutes()
    .alias('headway_minutes')
])

# Remove first observation at each stop (no previous bus to compare)
df_headway = df_headway.filter(pl.col('headway_minutes').is_not_null())

# Filter unrealistic headways (< 1 min likely same bus, > 180 min is gap in service)
df_headway = df_headway.filter(
    (pl.col('headway_minutes') >= 1) & 
    (pl.col('headway_minutes') <= 180)
)

print(f"✓ Calculated {df_headway.shape[0]:,} headway observations")

# ============================================================================
# STEP 4: ROUTE-LEVEL RELIABILITY METRICS
# ============================================================================
print("\n[STEP 4] Calculating reliability metrics by route...")

"""
KEY METRICS:
1. Mean Headway: Average time between buses
2. Headway Std Dev: Variability in service
3. Coefficient of Variation (CV): Std Dev / Mean (reliability indicator)
   - CV < 0.3: Reliable
   - CV 0.3-0.6: Moderate
   - CV > 0.6: Unreliable
4. Bunching Rate: % of headways < 50% of mean (buses too close)
5. Gapping Rate: % of headways > 150% of mean (long waits)
"""

route_reliability = df_headway.group_by('route_id').agg([
    pl.count().alias('n_observations'),
    pl.col('headway_minutes').mean().alias('mean_headway'),
    pl.col('headway_minutes').median().alias('median_headway'),
    pl.col('headway_minutes').std().alias('std_headway'),
    pl.col('headway_minutes').min().alias('min_headway'),
    pl.col('headway_minutes').max().alias('max_headway'),
    pl.col('virtual_stop_id').n_unique().alias('n_stops')
])

# Calculate coefficient of variation (CV)
route_reliability = route_reliability.with_columns([
    (pl.col('std_headway') / pl.col('mean_headway')).alias('headway_cv')
])

# Calculate bunching and gapping rates
df_with_rates = df_headway.join(
    route_reliability.select(['route_id', 'mean_headway']),
    on='route_id'
)

bunching_gapping = df_with_rates.group_by('route_id').agg([
    (pl.col('headway_minutes') < (pl.col('mean_headway') * 0.5)).sum().alias('bunching_count'),
    (pl.col('headway_minutes') > (pl.col('mean_headway') * 1.5)).sum().alias('gapping_count'),
    pl.count().alias('total_count')
])

bunching_gapping = bunching_gapping.with_columns([
    (pl.col('bunching_count') / pl.col('total_count') * 100).alias('bunching_rate'),
    (pl.col('gapping_count') / pl.col('total_count') * 100).alias('gapping_rate')
])

# Merge all metrics
route_reliability = route_reliability.join(
    bunching_gapping.select(['route_id', 'bunching_rate', 'gapping_rate']),
    on='route_id'
)

# Filter routes with sufficient data (at least 100 observations)
route_reliability = route_reliability.filter(pl.col('n_observations') >= 100)

# Sort by CV (worst first)
route_reliability = route_reliability.sort('headway_cv', descending=True)

print(f"✓ Analyzed {route_reliability.shape[0]} routes with sufficient data")

# ============================================================================
# STEP 5: DISPLAY RESULTS
# ============================================================================
print("\n[STEP 5] RELIABILITY RANKINGS")
print("="*80)

print("\n📊 TOP 15 MOST UNRELIABLE ROUTES (Highest Headway Variability)")
print("-"*80)
print("CV > 0.6 = Unreliable | CV 0.3-0.6 = Moderate | CV < 0.3 = Reliable")
print()

worst_routes = route_reliability.head(15).to_pandas()
worst_routes['reliability_rating'] = worst_routes['headway_cv'].apply(
    lambda x: '🔴 Unreliable' if x > 0.6 else ('🟡 Moderate' if x > 0.3 else '🟢 Reliable')
)

for idx, row in worst_routes.iterrows():
    print(f"Route {row['route_id']:8s} | CV: {row['headway_cv']:.3f} {row['reliability_rating']}")
    print(f"  Mean Headway: {row['mean_headway']:.1f} min (±{row['std_headway']:.1f} min)")
    print(f"  Range: {row['min_headway']:.1f} - {row['max_headway']:.1f} min")
    print(f"  Bunching: {row['bunching_rate']:.1f}% | Gapping: {row['gapping_rate']:.1f}%")
    print()

print("\n📊 TOP 10 MOST RELIABLE ROUTES (Lowest Headway Variability)")
print("-"*80)

best_routes = route_reliability.sort('headway_cv').head(10).to_pandas()
for idx, row in best_routes.iterrows():
    print(f"Route {row['route_id']:8s} | CV: {row['headway_cv']:.3f} 🟢")
    print(f"  Mean Headway: {row['mean_headway']:.1f} min (±{row['std_headway']:.1f} min)")
    print()

# ============================================================================
# STEP 6: STATISTICAL SUMMARY
# ============================================================================
print("\n[STEP 6] SYSTEM-WIDE SUMMARY")
print("="*80)

total_routes = route_reliability.shape[0]
unreliable_routes = route_reliability.filter(pl.col('headway_cv') > 0.6).shape[0]
moderate_routes = route_reliability.filter(
    (pl.col('headway_cv') >= 0.3) & (pl.col('headway_cv') <= 0.6)
).shape[0]
reliable_routes = route_reliability.filter(pl.col('headway_cv') < 0.3).shape[0]

print(f"Total routes analyzed: {total_routes}")
print(f"  🔴 Unreliable (CV > 0.6):     {unreliable_routes} ({unreliable_routes/total_routes*100:.1f}%)")
print(f"  🟡 Moderate (CV 0.3-0.6):     {moderate_routes} ({moderate_routes/total_routes*100:.1f}%)")
print(f"  🟢 Reliable (CV < 0.3):       {reliable_routes} ({reliable_routes/total_routes*100:.1f}%)")

avg_cv = route_reliability.select(pl.col('headway_cv').mean())[0, 0]
avg_bunching = route_reliability.select(pl.col('bunching_rate').mean())[0, 0]
avg_gapping = route_reliability.select(pl.col('gapping_rate').mean())[0, 0]

print(f"\nSystem-wide averages:")
print(f"  Average CV: {avg_cv:.3f}")
print(f"  Average bunching rate: {avg_bunching:.1f}%")
print(f"  Average gapping rate: {avg_gapping:.1f}%")

# ============================================================================
# STEP 7: PEAK VS OFF-PEAK COMPARISON
# ============================================================================
print("\n[STEP 7] PEAK VS OFF-PEAK RELIABILITY")
print("="*80)

# Define peak hours: 7-9 AM and 5-7 PM
df_headway_peak = df_headway.with_columns([
    pl.when(
        ((pl.col('hour') >= 7) & (pl.col('hour') < 9)) |
        ((pl.col('hour') >= 17) & (pl.col('hour') < 19))
    )
    .then(pl.lit('Peak'))
    .otherwise(pl.lit('Off-Peak'))
    .alias('period')
])

peak_comparison = df_headway_peak.group_by('period').agg([
    pl.col('headway_minutes').mean().alias('mean_headway'),
    pl.col('headway_minutes').std().alias('std_headway'),
    pl.count().alias('n_observations')
])

peak_comparison = peak_comparison.with_columns([
    (pl.col('std_headway') / pl.col('mean_headway')).alias('cv')
])

print(peak_comparison)

# ============================================================================
# STEP 8: SAVE RESULTS
# ============================================================================
print("\n[STEP 8] Saving results...")

# Create output directory
import os
os.makedirs('outputs/headway_analysis', exist_ok=True)

# Save full results
route_reliability.write_csv('outputs/headway_analysis/route_reliability_rankings.csv')
print("✓ Saved: outputs/headway_analysis/route_reliability_rankings.csv")

# Save worst routes for policy focus
route_reliability.head(20).write_csv('outputs/headway_analysis/worst_20_routes.csv')
print("✓ Saved: outputs/headway_analysis/worst_20_routes.csv")

# Save summary statistics
summary_df = pl.DataFrame({
    'metric': ['Total Routes', 'Unreliable Routes', 'Moderate Routes', 'Reliable Routes',
               'Avg CV', 'Avg Bunching Rate', 'Avg Gapping Rate'],
    'value': [float(total_routes), float(unreliable_routes), float(moderate_routes), float(reliable_routes),
              float(avg_cv), float(avg_bunching), float(avg_gapping)]
})
summary_df.write_csv('outputs/headway_analysis/system_summary.csv')
print("✓ Saved: outputs/headway_analysis/system_summary.csv")

# ============================================================================
# STEP 9: CREATE VISUALIZATIONS
# ============================================================================
print("\n[STEP 9] Creating visualizations...")

# Convert to pandas for plotting
route_rel_pd = route_reliability.to_pandas()

# Visualization 1: Distribution of Headway CV
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: CV Distribution
axes[0, 0].hist(route_rel_pd['headway_cv'], bins=30, edgecolor='black', alpha=0.7)
axes[0, 0].axvline(0.3, color='green', linestyle='--', label='Reliable threshold')
axes[0, 0].axvline(0.6, color='red', linestyle='--', label='Unreliable threshold')
axes[0, 0].set_xlabel('Coefficient of Variation (CV)')
axes[0, 0].set_ylabel('Number of Routes')
axes[0, 0].set_title('Distribution of Headway Reliability Across Routes')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Top 20 Worst Routes
worst_20 = route_rel_pd.nlargest(20, 'headway_cv')
axes[0, 1].barh(range(len(worst_20)), worst_20['headway_cv'], color='coral')
axes[0, 1].set_yticks(range(len(worst_20)))
axes[0, 1].set_yticklabels(worst_20['route_id'])
axes[0, 1].set_xlabel('Coefficient of Variation')
axes[0, 1].set_title('Top 20 Most Unreliable Routes')
axes[0, 1].axvline(0.6, color='red', linestyle='--', alpha=0.5)
axes[0, 1].invert_yaxis()
axes[0, 1].grid(True, alpha=0.3, axis='x')

# Plot 3: Mean Headway vs CV (scatter)
axes[1, 0].scatter(route_rel_pd['mean_headway'], route_rel_pd['headway_cv'], 
                   alpha=0.6, s=50)
axes[1, 0].set_xlabel('Mean Headway (minutes)')
axes[1, 0].set_ylabel('Coefficient of Variation')
axes[1, 0].set_title('Headway vs Reliability')
axes[1, 0].axhline(0.6, color='red', linestyle='--', alpha=0.5, label='Unreliable')
axes[1, 0].axhline(0.3, color='green', linestyle='--', alpha=0.5, label='Reliable')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Bunching vs Gapping
axes[1, 1].scatter(route_rel_pd['bunching_rate'], route_rel_pd['gapping_rate'], 
                   alpha=0.6, s=50, c=route_rel_pd['headway_cv'], cmap='RdYlGn_r')
axes[1, 1].set_xlabel('Bunching Rate (%)')
axes[1, 1].set_ylabel('Gapping Rate (%)')
axes[1, 1].set_title('Service Irregularity: Bunching vs Gapping')
cbar = plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])
cbar.set_label('Headway CV')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/headway_analysis/reliability_overview.png', dpi=300, bbox_inches='tight')
print("✓ Saved: outputs/headway_analysis/reliability_overview.png")
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)

print(f"""
KEY FINDINGS FOR POLICY COMMENTARY:

1. SERVICE RELIABILITY CRISIS
   • {unreliable_routes} out of {total_routes} routes ({unreliable_routes/total_routes*100:.0f}%) are UNRELIABLE
   • Average CV of {avg_cv:.2f} indicates high system-wide variability
   • Passengers face unpredictable waiting times

2. WORST-PERFORMING ROUTES
   • Route {worst_routes.iloc[0]['route_id']}: CV = {worst_routes.iloc[0]['headway_cv']:.2f}
     ({worst_routes.iloc[0]['bunching_rate']:.0f}% bunching, {worst_routes.iloc[0]['gapping_rate']:.0f}% gapping)
   • These routes need IMMEDIATE operational intervention

3. OPERATIONAL FAILURES
   • {avg_bunching:.1f}% of services show bus bunching (wasted capacity)
   • {avg_gapping:.1f}% show excessive gaps (stranded passengers)

NEXT STEPS:
1. Review outputs/headway_analysis/ folder for detailed data
2. Use worst_20_routes.csv to prioritize interventions
3. Run Service Coverage Analysis next
4. Draft policy section on reliability crisis

FILES CREATED:
• route_reliability_rankings.csv - Full route analysis
• worst_20_routes.csv - Priority intervention list
• system_summary.csv - System-wide metrics
• reliability_overview.png - Visual summary
""")

print("="*80)