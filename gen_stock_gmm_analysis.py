import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import requests  # used to call the FMP API
import os

from API_KEY import API_KEY

# -----------------------------
# 1. Load Data from CSV and Local Collection File
# -----------------------------
print("Loading CSV data from 'stock_features.csv' ...")
df_csv = pd.read_csv('stock_features.csv')
print(f"CSV data loaded with {df_csv.shape[0]} rows.")

# Attempt to import and load additional data from data_collection.py if it exists.
try:
    import data_collection  # Ensure this file is in the same directory if available.
    df_collection = data_collection.load_data()
    print(f"Additional data loaded from 'data_collection.py' with {df_collection.shape[0]} rows.")
except Exception as e:
    print("No additional local data found (data_collection.py not loaded). Reason:", e)
    df_collection = pd.DataFrame()

# Combine data from CSV and data_collection (if any)
if not df_collection.empty:
    df_combined = pd.concat([df_csv, df_collection], ignore_index=True)
    # Remove duplicate stocks (based on 'Symbol')
    df_combined = df_combined.drop_duplicates(subset=['Symbol'], keep='first')
    print(f"Combined data has {df_combined.shape[0]} rows after merging.")
else:
    df_combined = df_csv.copy()
    print("Proceeding with CSV data only.")

# Assign to df for further analysis.
df = df_combined.copy()


# -----------------------------
# 2. Define Functions
# -----------------------------
def calculate_score(value, sector_values, inverse=False):
    """
    Calculate a score (between 1 and 10) based on the percentile rank within a sector.
    If inverse is True, lower values yield a higher score.
    """
    # If value is NaN, return NaN; percentile calculation will then ignore the row.
    if pd.isna(value):
        return np.nan
    percentile = stats.percentileofscore(sector_values, value)
    if inverse:
        percentile = 100 - percentile
    # Convert percentile to score in 1-10 range.
    score = 1 + (percentile / 100) * 9
    return score

def fetch_stock_from_fmp(symbol, api_key):
    """
    Fetch data for a specific stock symbol from FMP using two endpoints:
      1. The profile endpoint for basic information.
      2. The ratios endpoint (ttm) for key financial ratios.
      
    Returns a dictionary with keys matching the CSV’s expected columns.
    """
    profile_url = f"https://financialmodelingprep.com/api/v3/profile/{symbol}?apikey={api_key}"
    ratios_url = f"https://financialmodelingprep.com/api/v3/ratios-ttm/{symbol}?apikey={api_key}"
    
    profile_response = requests.get(profile_url)
    ratios_response = requests.get(ratios_url)
    
    if profile_response.status_code != 200:
        print(f"Error fetching profile data for {symbol}: HTTP {profile_response.status_code}")
        return None
    if ratios_response.status_code != 200:
        print(f"Error fetching ratios data for {symbol}: HTTP {ratios_response.status_code}")
        return None

    profile_data = profile_response.json()
    ratios_data = ratios_response.json()
    
    if not profile_data:
        print(f"No profile data found for {symbol}")
        return None
    profile = profile_data[0]  # take the first (and typically only) entry

    # Use the latest ratios entry if available.
    if ratios_data:
        ratios = ratios_data[0]
    else:
        ratios = {}

    # Build 'Sector & Industry' string (fallback to "Unknown" if necessary)
    sector = profile.get('sector')
    industry = profile.get('industry')
    if sector and industry:
        sector_industry = f"{sector} - {industry}"
    else:
        sector_industry = "Unknown"
    
    # Map fields from API data to the DataFrame columns.
    row = {
        "Symbol": symbol,
        "Sector & Industry": sector_industry,
        # The following fields are not provided by the API so default to np.nan;
        # later we will fill these missing values using imputation.
        "Change in Market Cap (3Y)": np.nan,
        "Market Cap vs Sector Size": np.nan,
        "Average Trading Volume": profile.get("volAvg", np.nan),
        "Trading Volume vs Sector": np.nan,
        "Beta vs Sector": profile.get("beta", np.nan),
        "ROI": np.nan,  # Not fetched from API
        "PEG Ratio": ratios.get("pegRatioTTM", np.nan),
        "Current Ratio": ratios.get("currentRatioTTM", np.nan),
        "ROE": ratios.get("roeTTM", np.nan),
        "PE Ratio": ratios.get("peRatioTTM", np.nan),
        "Reddit Posts (1Y)": np.nan  # Not available from FMP API
    }
    return row

def add_missing_stock(df, symbol, api_key):
    """
    Check if a given stock symbol is in df. If not, use the FMP API to fetch data
    and append a new row to the DataFrame.
    """
    if symbol in df['Symbol'].values:
        print(f"{symbol} is already in the dataset.")
        return df
    print(f"{symbol} not found in dataset. Fetching data from FMP API...")
    row_data = fetch_stock_from_fmp(symbol, api_key)
    if row_data is None:
        print(f"Failed to fetch data for {symbol}.")
        return df
    # Convert row_data dict to DataFrame and append.
    new_row = pd.DataFrame([row_data])
    df = pd.concat([df, new_row], ignore_index=True)
    print(f"Data for {symbol} added successfully.")
    return df


# -----------------------------
# 3. Check for Missing Stocks and Append via FMP API
# -----------------------------
# Define your target stocks (modify as necessary)
target_stocks = ['NVDA', 'AMD', 'KO', 'XOM', 'NKE', 'INTC', 'AAPL', 'MU']

# For each target stock, if it's not in df, fetch and append it.
for symbol in target_stocks:
    df = add_missing_stock(df, symbol, API_KEY)


# -----------------------------
# 4. Impute Missing Numeric Values
# -----------------------------
# For each expected metric column (used for score calculations) we fill missing values
# with the overall mean derived from the dataset.
expected_columns = [
    'Change in Market Cap (3Y)',
    'Market Cap vs Sector Size',
    'Average Trading Volume',
    'Trading Volume vs Sector',
    'Beta vs Sector',
    'ROI',
    'PEG Ratio',
    'Current Ratio',
    'ROE',
    'PE Ratio',
    'Reddit Posts (1Y)'
]

for col in expected_columns:
    if col in df.columns:
        # Convert column to numeric (forcing non-convertible values to NaN)
        df[col] = pd.to_numeric(df[col], errors='coerce')
        mean_value = df[col].mean()
        df[col].fillna(mean_value, inplace=True)

# Ensure 'Sector & Industry' is not missing.
df['Sector & Industry'].fillna("Unknown", inplace=True)


# -----------------------------
# 5. Define Score Metrics and Calculate Impact Scores
# -----------------------------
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
        'weight': 5.26   # 5% scaled
    },
    'Volume vs Sector': {
        'column': 'Trading Volume vs Sector',
        'inverse': False,
        'weight': 5.26   # 5% scaled
    },
    'Sector Risk': {
        'column': 'Beta vs Sector',
        'inverse': True,  # Lower beta is better
        'weight': 5.26   # 5% scaled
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
        'weight': 5.26   # 5% scaled
    },
    'Profitability': {
        'column': 'ROE',
        'inverse': False,
        'weight': 5.26   # 5% scaled
    },
    'Valuation': {
        'column': 'PE Ratio',
        'inverse': True,  # Lower PE is better
        'weight': 5.26   # 5% scaled
    },
    'Social Impact': {
        'column': 'Reddit Posts (1Y)',
        'inverse': False,
        'weight': 21.05  # 20% scaled
    }
}

print("\nCalculating Impact Scores...")
for metric_name, metric_info in metrics.items():
    score_column = f'{metric_name}_Score'
    weighted_score_column = f'{metric_name}_Weighted'
    
    # Calculate the score within each sector group.
    df[score_column] = df.groupby('Sector & Industry')[metric_info['column']] \
                          .transform(lambda x: x.apply(lambda v: calculate_score(v, x, metric_info['inverse'])))
    
    # Calculate weighted scores.
    df[weighted_score_column] = df[score_column] * metric_info['weight']
    print(f"Calculated {metric_name}: Average Score = {df[score_column].mean():.2f}")

# Sum all weighted scores to obtain the overall Impact Score.
weighted_columns = [f'{metric}_Weighted' for metric in metrics.keys()]
df['Impact_Score'] = df[weighted_columns].sum(axis=1)

# Normalize Impact_Score to 0-100 scale.
df['Impact_Score'] = ((df['Impact_Score'] - df['Impact_Score'].min()) / 
                      (df['Impact_Score'].max() - df['Impact_Score'].min())) * 100


# -----------------------------
# 6. Output & Visualizations
# -----------------------------
print("\nTop 10 Companies by Impact Score:")
top_10 = df.nlargest(10, 'Impact_Score')[['Symbol', 'Sector & Industry', 'Impact_Score']]
print(top_10)

# Display sector averages.
sector_scores = df.groupby('Sector & Industry')['Impact_Score'].agg(['mean', 'std', 'count']).round(2)
print("\nSector Impact Scores:")
print(sector_scores.sort_values('mean', ascending=False))


# Plot Impact Score Distribution.
plt.figure(figsize=(12, 6))
sns.histplot(data=df, x='Impact_Score', bins=20)
plt.title('Distribution of Impact Scores')
plt.xlabel('Impact Score')
plt.ylabel('Count')
plt.show()


# Visualize score components for a set of target companies.
plt.figure(figsize=(15, 8))
companies = df[df['Symbol'].isin(target_stocks)].sort_values('Impact_Score', ascending=False)

score_data = []
for _, row in companies.iterrows():
    for metric in metrics.keys():
        score_data.append({
            'Company': row['Symbol'],
            'Metric': metric,
            'Score': row[f'{metric}_Score'],
            'Weight': metrics[metric]['weight']
        })

score_df = pd.DataFrame(score_data)
pivot_data = score_df.pivot(index='Company', columns='Metric', values='Score')

plt.figure(figsize=(15, 10))
sns.heatmap(pivot_data, annot=True, cmap='YlOrRd', fmt='.1f')
plt.title('Score Components for Target Companies')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Plot overall impact scores for target companies.
plt.figure(figsize=(12, 6))
impact_scores = companies.set_index('Symbol')['Impact_Score']
bars = plt.bar(impact_scores.index, impact_scores.values)
plt.title('Overall Impact Scores for Target Companies')
plt.xlabel('Company')
plt.ylabel('Impact Score')

# Add value labels on top of each bar.
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}', ha='center', va='bottom')

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# -----------------------------
# 7. Save Results to CSV
# -----------------------------
score_columns = [f'{metric}_Score' for metric in metrics.keys()]
weighted_columns = [f'{metric}_Weighted' for metric in metrics.keys()]
output_columns = ['Symbol', 'Sector & Industry', 'Impact_Score'] + score_columns + weighted_columns

output_filename = 'impact_analysis_results.csv'
df[output_columns].to_csv(output_filename, index=False)
print(f"\nResults saved to '{output_filename}'.")


# -----------------------------
# 8. Detailed Analysis for Specific Stocks
# -----------------------------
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
