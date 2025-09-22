import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
from scipy.special import expit  # Sigmoid function

def compute_sector_impact_scores(df, sector_col="Sector & Industry", n_components=2):
    """
    For each group defined by the sector (or sector & industry), reduce the numeric features to a 
    single dimension and fit a Gaussian Mixture Model (GMM). Instead of taking the raw probability,
    we compute the difference in weighted log probabilities between the two GMM components and pass
    that difference through a logistic function (sigmoid) to yield a continuous impact score
    between 0 and 1.
    
    Parameters:
      df: pandas DataFrame containing stock features.
      sector_col: the name of the column used to group the data.
      n_components: number of GMM mixture components (default 2).
    
    Returns:
      A DataFrame with an additional "ImpactScore" column.
    """
    scored_dfs = []
    
    # Process each group separately.
    for sector, df_sector in df.groupby(sector_col):
        df_sector = df_sector.copy()  # work on a copy

        # Select numeric columns.
        numeric_cols = df_sector.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            df_sector["ImpactScore"] = 0.5
            scored_dfs.append(df_sector)
            continue

        # Extract numeric data.
        X = df_sector[numeric_cols].values

        # Impute missing values.
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(X)
        
        # If too few samples, assign default score.
        if X_imputed.shape[0] < n_components:
            df_sector["ImpactScore"] = 0.5
            scored_dfs.append(df_sector)
            continue

        # Standardize the features.
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)
        
        # Use PCA to reduce to one dimension.
        pca = PCA(n_components=1)
        X_reduced = pca.fit_transform(X_scaled)
        
        # Fit GMM on the reduced data.
        gmm = GaussianMixture(n_components=n_components, random_state=42)
        gmm.fit(X_reduced)
        
        # Compute weighted log probabilities for each component.
        # (This is a private method; if it changes in the future,
        # you might need another approach to compute per-component log probs.)
        log_probs = gmm._estimate_weighted_log_prob(X_reduced)  # shape: (n_samples, n_components)
        
        # Identify which component has the higher mean (assumed to be "high-impact").
        comp_means = gmm.means_.flatten()
        high_impact_comp = np.argmax(comp_means)
        other_comp = 1 - high_impact_comp  # because n_components=2
        
        # Compute the log probability difference.
        diff = log_probs[:, high_impact_comp] - log_probs[:, other_comp]
        
        # Pass the difference through a sigmoid to get a continuous score.
        impact_scores = expit(diff)
        df_sector["ImpactScore"] = impact_scores
        
        scored_dfs.append(df_sector)
        
    combined_df = pd.concat(scored_dfs, ignore_index=True)
    return combined_df

def main():
    input_csv = "stock_features.csv"
    
    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        print("Error loading CSV:", e)
        return

    # Check for grouping column.
    expected_sector_col = "Sector & Industry"
    if expected_sector_col not in df.columns:
        print(f"Error: Column '{expected_sector_col}' not found in your CSV.")
        print("Available columns are:", df.columns.tolist())
        return

    # Compute impact scores.
    scored_df = compute_sector_impact_scores(df, sector_col=expected_sector_col, n_components=2)
    
    # ======================================
    # Specify the tickers you want to output.
    # If you leave the list empty, no filtering will occur.
    selected_tickers = ["AAPL", "GOOGL", "MSFT", "TSLA", "NVDA", "AMD"]  # Modify this list as needed.
    # ======================================

    # Filter by ticker if "Symbol" exists.
    if "Symbol" in scored_df.columns:
        filtered_df = scored_df[scored_df["Symbol"].isin(selected_tickers)]
        if filtered_df.empty:
            print("No matching stocks found for the selected tickers:", selected_tickers)
            return
    else:
        print("No 'Symbol' column found in the DataFrame. Cannot filter by ticker.")
        return

    # Print the filtered impact scores.
    print("\nFiltered Impact Scores:")
    print(filtered_df[['Symbol', expected_sector_col, "ImpactScore"]])
    
    # Plot the filtered impact scores.
    plt.figure(figsize=(10, 6))
    plt.scatter(filtered_df["Symbol"], filtered_df["ImpactScore"], s=100, alpha=0.8)
    
    plt.xlabel('Stock Symbol')
    plt.ylabel('Impact Score')
    plt.title('Impact Scores for Selected Stocks')
    plt.xticks(rotation=45)
    plt.ylim(0, 1)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
