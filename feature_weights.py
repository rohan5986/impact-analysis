import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# -----------------------------
# 1. Load Your Data and Define Features
# -----------------------------
# Load your cleaned data from the CSV file.
df = pd.read_csv('stock_features.csv')

def calculate_score(value, sector_values, inverse=False):
    """Calculate score (1-10) based on percentile rank within sector"""
    percentile = stats.percentileofscore(sector_values, value)
    if inverse:
        percentile = 100 - percentile
    # Convert percentile to 1-10 score
    score = 1 + (percentile / 100) * 9
    return score

# Define metrics and their properties
metrics = {
    'Market Cap Growth': {
        'column': 'Change in Market Cap (3Y)',
        'inverse': False,
        'weight': 10.53  # 10% scaled
    },
    'Market Size': {
        'column': 'Market Cap vs Sector Size',
        'inverse': False,
        'weight': 10.53  # 10% scaled
    },
    'Trading Volume': {
        'column': 'Average Trading Volume',
        'inverse': False,
        'weight': 5.26  # 5% scaled
    },
    'Volume vs Sector': {
        'column': 'Trading Volume vs Sector',
        'inverse': False,
        'weight': 5.26  # 5% scaled
    },
    'Sector Risk': {
        'column': 'Beta vs Sector',
        'inverse': True,  # Lower beta indicates lower risk
        'weight': 5.26  # 5% scaled
    },
    'Investment Return': {
        'column': 'ROI',
        'inverse': False,
        'weight': 15.79  # 15% scaled
    },
    'Growth Value': {
        'column': 'PEG Ratio',
        'inverse': True,  # Lower PEG is better
        'weight': 10.53  # 10% scaled
    },
    'Liquidity': {
        'column': 'Current Ratio',
        'inverse': False,
        'weight': 5.26  # 5% scaled
    },
    'Profitability': {
        'column': 'ROE',  # Using ROE as primary profitability metric
        'inverse': False,
        'weight': 5.26  # 5% scaled
    },
    'Valuation': {
        'column': 'PE Ratio',
        'inverse': True,  # Lower PE is better
        'weight': 5.26  # 5% scaled
    },
    'Social Impact': {
        'column': 'Reddit Posts (1Y)',
        'inverse': False,
        'weight': 21.05  # 20% scaled
    }
}

# Calculate scores for each metric within sectors
print("\nCalculating Impact Scores...")
for metric_name, metric_info in metrics.items():
    score_column = f'{metric_name}_Score'
    weighted_score_column = f'{metric_name}_Weighted'
    
    # Calculate scores within each sector
    df[score_column] = df.groupby('Sector & Industry')[metric_info['column']].transform(
        lambda x: x.apply(lambda v: calculate_score(v, x, metric_info['inverse']))
    )
    
    # Calculate weighted scores
    df[weighted_score_column] = df[score_column] * metric_info['weight']
    print(f"Calculated {metric_name}: Average Score = {df[score_column].mean():.2f}")

# Calculate total impact score (sum of weighted scores)
weighted_columns = [f'{metric}_Weighted' for metric in metrics.keys()]
df['Impact_Score'] = df[weighted_columns].sum(axis=1)

# Normalize to 0-100 scale
df['Impact_Score'] = ((df['Impact_Score'] - df['Impact_Score'].min()) / 
                     (df['Impact_Score'].max() - df['Impact_Score'].min())) * 100

# Print top companies by impact score
print("\nTop 10 Companies by Impact Score:")
top_10 = df.nlargest(10, 'Impact_Score')[['Symbol', 'Sector & Industry', 'Impact_Score']]
print(top_10)

# Calculate sector averages
sector_scores = df.groupby('Sector & Industry')['Impact_Score'].agg(['mean', 'std', 'count']).round(2)
print("\nSector Impact Scores:")
print(sector_scores.sort_values('mean', ascending=False))

# -----------------------------
# 2. Visualizations
# -----------------------------
# Plot Impact Score Distribution
plt.figure(figsize=(12, 6))
sns.histplot(data=df, x='Impact_Score', bins=20)
plt.title('Distribution of Impact Scores')
plt.xlabel('Impact Score')
plt.ylabel('Count')
plt.show()

# Plot Target Companies' Score Components
plt.figure(figsize=(15, 8))
target_stocks = ['NVDA', 'AMD', 'KO', 'XOM', 'NKE', 'INTC', 'AAPL', 'MU']
companies = df[df['Symbol'].isin(target_stocks)].sort_values('Impact_Score', ascending=False)

data = []
for _, row in companies.iterrows():
    for metric in metrics.keys():
        data.append({
            'Company': row['Symbol'],
            'Metric': metric,
            'Score': row[f'{metric}_Score'],
            'Weight': metrics[metric]['weight']
        })

score_df = pd.DataFrame(data)
pivot_data = score_df.pivot(index='Company', columns='Metric', values='Score')

plt.figure(figsize=(15, 10))
sns.heatmap(pivot_data, annot=True, cmap='YlOrRd', fmt='.1f')
plt.title('Score Components for Target Companies')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Add new visualization for overall impact scores
plt.figure(figsize=(12, 6))
impact_scores = companies.set_index('Symbol')['Impact_Score']
bars = plt.bar(impact_scores.index, impact_scores.values)
plt.title('Overall Impact Scores for Target Companies')
plt.xlabel('Company')
plt.ylabel('Impact Score')

# Add value labels on top of each bar
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}',
             ha='center', va='bottom')

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -----------------------------
# 3. Save Results
# -----------------------------
# Prepare columns for output
score_columns = [f'{metric}_Score' for metric in metrics.keys()]
weighted_columns = [f'{metric}_Weighted' for metric in metrics.keys()]
output_columns = ['Symbol', 'Sector & Industry', 'Impact_Score'] + score_columns + weighted_columns

# Save to CSV
df[output_columns].to_csv('impact_analysis_results.csv', index=False)
print("\nResults saved to 'impact_analysis_results.csv'")

# -----------------------------
# 4. Specific Stock Analysis
# -----------------------------
target_stocks = ['NVDA', 'AMD', 'KO', 'XOM', 'NKE', 'INTC', 'AAPL', 'MU']
print("\nDetailed Analysis for Selected Stocks:")
print("=" * 100)

selected_stocks = df[df['Symbol'].isin(target_stocks)].copy()
selected_stocks = selected_stocks.sort_values('Impact_Score', ascending=False)

for _, stock in selected_stocks.iterrows():
    print(f"\nStock: {stock['Symbol']} ({stock['Sector & Industry']})")
    print(f"Overall Impact Score: {stock['Impact_Score']:.2f}")
    print("\nComponent Scores (1-10) and Weights:")
    print("-" * 50)
    for metric in metrics.keys():
        score = stock[f'{metric}_Score']
        weight = metrics[metric]['weight']
        weighted_score = stock[f'{metric}_Weighted']
        print(f"{metric:15s}: Score = {score:.2f}, Weight = {weight:.1f}%, Weighted Score = {weighted_score:.2f}")
    print("-" * 50)
