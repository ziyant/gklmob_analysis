"""
GKLMOB Service Coverage Analysis
November 2025 - Rapid KL Bus System

This script analyzes geographic service coverage to identify:
- Which neighborhoods have bus service
- Service density and frequency by area
- Coverage gaps and underserved communities
- Peak vs off-peak service availability
- Equity implications of service distribution
"""

import polars as pl
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import HeatMap
import numpy as np
from shapely.geometry import Point
import warnings
warnings.filterwarnings('ignore')

# Visualization settings
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

print("="*80)
print("SERVICE COVERAGE ANALYSIS - RAPID KL BUSES")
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
    pl.col("vehicle_id")
])

# Add time components
df = df.with_columns([
    pl.col('timestamp').dt.hour().alias('hour'),
    pl.col('timestamp').dt.weekday().alias('weekday'),
    pl.col('timestamp').dt.date().alias('date')
])

print(f"✓ Loaded {df.shape[0]:,} GPS records")

# ============================================================================
# STEP 2: GEOGRAPHIC BOUNDS AND GRID SETUP
# ============================================================================
print("\n[STEP 2] Analyzing geographic coverage...")

# Calculate bounds
lat_min = df.select(pl.col('latitude').min())[0, 0]
lat_max = df.select(pl.col('latitude').max())[0, 0]
lon_min = df.select(pl.col('longitude').min())[0, 0]
lon_max = df.select(pl.col('longitude').max())[0, 0]

center_lat = (lat_min + lat_max) / 2
center_lon = (lon_min + lon_max) / 2

print(f"Coverage area:")
print(f"  Latitude:  {lat_min:.4f} to {lat_max:.4f}")
print(f"  Longitude: {lon_min:.4f} to {lon_max:.4f}")
print(f"  Center: ({center_lat:.4f}, {center_lon:.4f})")

# Create spatial grid (500m cells for coverage analysis)
GRID_SIZE = 0.005  # approximately 500 meters

df = df.with_columns([
    (pl.col('latitude') / GRID_SIZE).floor().alias('lat_grid'),
    (pl.col('longitude') / GRID_SIZE).floor().alias('lon_grid')
])

# Create grid cell ID
df = df.with_columns([
    (pl.col('lat_grid').cast(pl.Utf8) + "_" + 
     pl.col('lon_grid').cast(pl.Utf8)).alias('grid_cell')
])

total_cells = df.select('grid_cell').n_unique()
print(f"✓ Created spatial grid: {total_cells:,} cells with bus activity")

# ============================================================================
# STEP 3: OVERALL SERVICE DENSITY
# ============================================================================
print("\n[STEP 3] Calculating service density...")

# Activity by grid cell
cell_activity = df.group_by('grid_cell').agg([
    pl.count().alias('total_pings'),
    pl.col('vehicle_id').n_unique().alias('unique_vehicles'),
    pl.col('route_id').n_unique().alias('unique_routes'),
    pl.col('lat_grid').first().alias('lat_grid'),
    pl.col('lon_grid').first().alias('lon_grid')
])

# Calculate cell center coordinates
cell_activity = cell_activity.with_columns([
    ((pl.col('lat_grid') + 0.5) * GRID_SIZE).alias('lat_center'),
    ((pl.col('lon_grid') + 0.5) * GRID_SIZE).alias('lon_center')
])

# Calculate pings per day
days_in_month = 30
cell_activity = cell_activity.with_columns([
    (pl.col('total_pings') / days_in_month).alias('pings_per_day')
])

print(f"Service density statistics:")
stats = cell_activity.select([
    pl.col('pings_per_day').mean().alias('mean'),
    pl.col('pings_per_day').median().alias('median'),
    pl.col('pings_per_day').max().alias('max'),
    pl.col('pings_per_day').min().alias('min')
])
print(f"  Mean pings/day per cell: {stats['mean'][0]:.0f}")
print(f"  Median: {stats['median'][0]:.0f}")
print(f"  Range: {stats['min'][0]:.0f} - {stats['max'][0]:.0f}")

# Classify cells by service level
cell_activity = cell_activity.with_columns([
    pl.when(pl.col('pings_per_day') >= 200)
    .then(pl.lit('High'))
    .when(pl.col('pings_per_day') >= 50)
    .then(pl.lit('Medium'))
    .when(pl.col('pings_per_day') >= 10)
    .then(pl.lit('Low'))
    .otherwise(pl.lit('Very Low'))
    .alias('service_level')
])

coverage_summary = cell_activity.group_by('service_level').agg([
    pl.count().alias('cell_count'),
    pl.col('pings_per_day').mean().alias('avg_pings')
])

print("\nCells by service level:")
print(coverage_summary.sort('avg_pings', descending=True))

# ============================================================================
# STEP 4: PEAK VS OFF-PEAK COVERAGE
# ============================================================================
print("\n[STEP 4] Comparing peak vs off-peak coverage...")

# Define time periods
df_periods = df.with_columns([
    pl.when(
        ((pl.col('hour') >= 7) & (pl.col('hour') < 9)) |
        ((pl.col('hour') >= 17) & (pl.col('hour') < 19))
    )
    .then(pl.lit('Peak'))
    .when((pl.col('hour') >= 9) & (pl.col('hour') < 17))
    .then(pl.lit('Midday'))
    .when((pl.col('hour') >= 19) & (pl.col('hour') < 23))
    .then(pl.lit('Evening'))
    .when(pl.col('hour') >= 5)
    .then(pl.lit('Early Morning'))
    .otherwise(pl.lit('Night'))
    .alias('period')
])

# Coverage by period
period_coverage = df_periods.group_by('period').agg([
    pl.count().alias('total_pings'),
    pl.col('grid_cell').n_unique().alias('cells_served'),
    pl.col('vehicle_id').n_unique().alias('vehicles_active'),
    pl.col('route_id').n_unique().alias('routes_active')
])

period_coverage = period_coverage.sort('total_pings', descending=True)
print("\nService by time period:")
print(period_coverage)

# Calculate coverage reduction off-peak
peak_cells = df_periods.filter(pl.col('period') == 'Peak').select('grid_cell').n_unique()
evening_cells = df_periods.filter(pl.col('period') == 'Evening').select('grid_cell').n_unique()
coverage_drop = (peak_cells - evening_cells) / peak_cells * 100

print(f"\n⚠ Evening coverage drops {coverage_drop:.1f}% compared to peak hours")
print(f"   Peak cells: {peak_cells:,} | Evening cells: {evening_cells:,}")

# ============================================================================
# STEP 5: ROUTE COVERAGE ANALYSIS
# ============================================================================
print("\n[STEP 5] Analyzing route coverage...")

# Geographic spread by route
route_coverage = df.group_by('route_id').agg([
    pl.col('grid_cell').n_unique().alias('cells_covered'),
    pl.count().alias('total_pings'),
    pl.col('latitude').min().alias('lat_min'),
    pl.col('latitude').max().alias('lat_max'),
    pl.col('longitude').min().alias('lon_min'),
    pl.col('longitude').max().alias('lon_max')
])

# Calculate route span (approximate length)
route_coverage = route_coverage.with_columns([
    ((pl.col('lat_max') - pl.col('lat_min')) + 
     (pl.col('lon_max') - pl.col('lon_min'))).alias('route_span')
])

route_coverage = route_coverage.sort('cells_covered', descending=True)

print("\nTop 10 routes by geographic coverage:")
print(route_coverage.head(10).select(['route_id', 'cells_covered', 'total_pings']))

print("\nRoutes with limited coverage (< 50 cells):")
limited_routes = route_coverage.filter(pl.col('cells_covered') < 50)
print(f"  {limited_routes.shape[0]} routes serve limited geographic areas")

# ============================================================================
# STEP 6: IDENTIFY COVERAGE GAPS
# ============================================================================
print("\n[STEP 6] Identifying potential coverage gaps...")

# Find areas with very low service
low_service = cell_activity.filter(pl.col('pings_per_day') < 10)
print(f"\nCells with very low service (< 10 pings/day): {low_service.shape[0]}")
print(f"  This represents {low_service.shape[0]/total_cells*100:.1f}% of served area")

# Sample some low-service locations
print("\nSample locations with minimal service:")
sample_low = low_service.sort('pings_per_day').head(5)
for row in sample_low.iter_rows(named=True):
    print(f"  Location ({row['lat_center']:.4f}, {row['lon_center']:.4f}): "
          f"{row['pings_per_day']:.1f} pings/day, {row['unique_routes']} routes")

# ============================================================================
# STEP 7: CREATE VISUALIZATIONS
# ============================================================================
print("\n[STEP 7] Creating visualizations...")

import os
os.makedirs('outputs/coverage_analysis', exist_ok=True)

# Convert to pandas for visualization
cell_activity_pd = cell_activity.to_pandas()

# Visualization 1: Service Density Histogram
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Distribution of service density
axes[0, 0].hist(cell_activity_pd['pings_per_day'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].axvline(200, color='green', linestyle='--', label='High service (200+)')
axes[0, 0].axvline(50, color='orange', linestyle='--', label='Medium service (50+)')
axes[0, 0].axvline(10, color='red', linestyle='--', label='Low service (10+)')
axes[0, 0].set_xlabel('Bus Activity (pings per day)')
axes[0, 0].set_ylabel('Number of Grid Cells')
axes[0, 0].set_title('Distribution of Service Density Across Coverage Area')
axes[0, 0].legend()
axes[0, 0].set_yscale('log')
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Service level breakdown
service_counts = cell_activity_pd['service_level'].value_counts()
colors = {'High': 'green', 'Medium': 'yellow', 'Low': 'orange', 'Very Low': 'red'}
service_colors = [colors[level] for level in service_counts.index]
axes[0, 1].bar(range(len(service_counts)), service_counts.values, color=service_colors)
axes[0, 1].set_xticks(range(len(service_counts)))
axes[0, 1].set_xticklabels(service_counts.index)
axes[0, 1].set_ylabel('Number of Grid Cells')
axes[0, 1].set_title('Grid Cells by Service Level')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Plot 3: Routes by coverage
route_coverage_pd = route_coverage.to_pandas()
axes[1, 0].scatter(route_coverage_pd['cells_covered'], 
                   route_coverage_pd['total_pings'],
                   alpha=0.6, s=50)
axes[1, 0].set_xlabel('Grid Cells Covered')
axes[1, 0].set_ylabel('Total GPS Pings (November)')
axes[1, 0].set_title('Route Coverage vs Activity')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_xscale('log')
axes[1, 0].set_yscale('log')

# Plot 4: Period comparison
period_coverage_pd = period_coverage.to_pandas()
period_order = ['Early Morning', 'Peak', 'Midday', 'Evening', 'Night']
period_coverage_pd = period_coverage_pd.set_index('period').reindex(period_order).reset_index()

x = range(len(period_coverage_pd))
width = 0.35

bars1 = axes[1, 1].bar([i - width/2 for i in x], period_coverage_pd['cells_served'], 
                       width, label='Cells Served', alpha=0.8)
bars2 = axes[1, 1].bar([i + width/2 for i in x], period_coverage_pd['vehicles_active'], 
                       width, label='Vehicles Active', alpha=0.8)

axes[1, 1].set_xlabel('Time Period')
axes[1, 1].set_ylabel('Count')
axes[1, 1].set_title('Service Coverage and Fleet Size by Time Period')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(period_coverage_pd['period'], rotation=45)
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('outputs/coverage_analysis/coverage_overview.png', dpi=300, bbox_inches='tight')
print("✓ Saved: outputs/coverage_analysis/coverage_overview.png")
plt.close()

# ============================================================================
# STEP 8: CREATE INTERACTIVE MAP
# ============================================================================
print("\n[STEP 8] Creating interactive coverage map...")

# Create base map centered on KL
m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=11,
    tiles='OpenStreetMap'
)

# Prepare heatmap data (sample for performance)
# Use all data but limit visualization points
sample_size = min(50000, len(cell_activity_pd))
sample_cells = cell_activity_pd.nlargest(sample_size, 'pings_per_day')

heat_data = [[row['lat_center'], row['lon_center'], row['pings_per_day']] 
             for _, row in sample_cells.iterrows()]

# Add heatmap layer
HeatMap(
    heat_data,
    radius=15,
    blur=20,
    max_zoom=13,
    gradient={
        0.0: 'blue',
        0.3: 'cyan',
        0.5: 'lime',
        0.7: 'yellow',
        1.0: 'red'
    }
).add_to(m)

# Add title
title_html = '''
<div style="position: fixed; 
     top: 10px; left: 50px; width: 400px; height: 90px; 
     background-color: white; border:2px solid grey; z-index:9999; 
     font-size:14px; padding: 10px">
     <h4 style="margin:0">Rapid KL Bus Service Coverage</h4>
     <p style="margin:5px 0">November 2025 - Heat indicates service density</p>
     <p style="margin:5px 0; font-size:12px">Red = High activity | Blue = Low activity</p>
</div>
'''
m.get_root().html.add_child(folium.Element(title_html))

# Save map
m.save('outputs/coverage_analysis/coverage_heatmap.html')
print("✓ Saved: outputs/coverage_analysis/coverage_heatmap.html")

# ============================================================================
# STEP 9: SAVE DETAILED RESULTS
# ============================================================================
print("\n[STEP 9] Saving detailed results...")

# Save cell-level data
cell_activity.write_csv('outputs/coverage_analysis/cell_service_density.csv')
print("✓ Saved: outputs/coverage_analysis/cell_service_density.csv")

# Save route coverage
route_coverage.write_csv('outputs/coverage_analysis/route_coverage_metrics.csv')
print("✓ Saved: outputs/coverage_analysis/route_coverage_metrics.csv")

# Save period comparison
period_coverage.write_csv('outputs/coverage_analysis/period_comparison.csv')
print("✓ Saved: outputs/coverage_analysis/period_comparison.csv")

# Save low-service areas for policy attention
low_service.write_csv('outputs/coverage_analysis/underserved_areas.csv')
print("✓ Saved: outputs/coverage_analysis/underserved_areas.csv")

# ============================================================================
# STEP 10: WEEKDAY VS WEEKEND COMPARISON
# ============================================================================
print("\n[STEP 10] Comparing weekday vs weekend coverage...")

df_day_type = df.with_columns([
    pl.when(pl.col('weekday') < 5)
    .then(pl.lit('Weekday'))
    .otherwise(pl.lit('Weekend'))
    .alias('day_type')
])

day_type_coverage = df_day_type.group_by('day_type').agg([
    pl.count().alias('total_pings'),
    pl.col('grid_cell').n_unique().alias('cells_served'),
    pl.col('vehicle_id').n_unique().alias('vehicles_active')
])

print("\nWeekday vs Weekend service:")
print(day_type_coverage)

# Calculate weekend coverage gap
weekday_cells = df_day_type.filter(pl.col('day_type') == 'Weekday').select('grid_cell').n_unique()
weekend_cells = df_day_type.filter(pl.col('day_type') == 'Weekend').select('grid_cell').n_unique()
weekend_gap = (weekday_cells - weekend_cells) / weekday_cells * 100

print(f"\n⚠ Weekend coverage is {weekend_gap:.1f}% less than weekday")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("COVERAGE ANALYSIS COMPLETE!")
print("="*80)

high_service = cell_activity.filter(pl.col('service_level') == 'High').shape[0]
medium_service = cell_activity.filter(pl.col('service_level') == 'Medium').shape[0]
low_service_count = cell_activity.filter(pl.col('service_level') == 'Low').shape[0]
very_low_service = cell_activity.filter(pl.col('service_level') == 'Very Low').shape[0]

print(f"""
KEY FINDINGS FOR POLICY COMMENTARY:

1. GEOGRAPHIC COVERAGE DISTRIBUTION
   • High service (200+ pings/day): {high_service:,} cells ({high_service/total_cells*100:.1f}%)
   • Medium service (50-200): {medium_service:,} cells ({medium_service/total_cells*100:.1f}%)
   • Low service (10-50): {low_service_count:,} cells ({low_service_count/total_cells*100:.1f}%)
   • Very low service (< 10): {very_low_service:,} cells ({very_low_service/total_cells*100:.1f}%)

2. TEMPORAL SERVICE GAPS
   • Evening coverage drops {coverage_drop:.1f}% vs peak hours
   • Weekend coverage drops {weekend_gap:.1f}% vs weekdays
   • Off-peak riders face reduced geographic access

3. ROUTE COVERAGE PATTERNS
   • Top route covers {route_coverage_pd.iloc[0]['cells_covered']} grid cells
   • {limited_routes.shape[0]} routes have limited geographic reach (< 50 cells)
   • Coverage highly concentrated in certain corridors

4. EQUITY IMPLICATIONS
   • {very_low_service:,} areas receive minimal service
   • Off-peak and weekend gaps disproportionately affect:
     - Shift workers
     - Weekend leisure travel
     - Evening activities
     - Communities outside peak corridors

OUTPUTS CREATED:
• coverage_overview.png - Visual summary of service distribution
• coverage_heatmap.html - Interactive map (open in browser)
• cell_service_density.csv - Detailed grid cell data
• route_coverage_metrics.csv - Route-level coverage
• period_comparison.csv - Time-based coverage variations
• underserved_areas.csv - Locations needing service expansion

NEXT STEPS:
1. Open coverage_heatmap.html in browser to explore geographic patterns
2. Cross-reference underserved areas with demographic data
3. Combine with headway analysis for comprehensive policy commentary
4. Identify priority corridors for service expansion/improvement
""")

print("="*80)
print("Analysis complete! Review outputs folder and share findings.")
print("="*80)