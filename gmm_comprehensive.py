import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from scipy.special import expit  # Sigmoid function


def compute_impact_scores(df, sector_col="Sector & Industry", n_components=2, temperature=5.0):
    """
    Computes an impact score (0 to 1) for each stock, based on a per-group (sector)
    Gaussian Mixture Model of PCA-reduced numeric features.

    For each group (defined by sector_col), the procedure is:
      1. Select numeric features and drop columns that are entirely missing.
      2. Impute missing values (mean strategy) and standardize them.
      3. Reduce the dimensions to 1 via PCA.
      4. Fit a 2-component GMM.
      5. Compute the difference of the weighted log probabilities for the
         component with the higher mean (“high-impact”) and the other component.
      6. Divide the difference by a temperature parameter and pass it through the
         sigmoid (expit) to obtain a score between 0 and 1.

    Parameters:
      df: pandas DataFrame containing your stock data.
      sector_col: column name used to group the stocks (e.g. "Sector & Industry").
      n_components: number of GMM components (should be 2).
      temperature: scaling factor for the log-probability difference.

    Returns:
      A DataFrame with an extra column "ImpactScore" (values between 0 and 1).
    """
    scored_dfs = []
    
    # Process each group (for example, each sector) separately.
    for sector, df_sector in df.groupby(sector_col):
        df_sector = df_sector.copy()
        
        # Drop numeric columns that have all missing values to avoid imputation warnings.
        df_sector = df_sector.dropna(axis=1, how='all')
        
        # Select numeric columns.
        numeric_cols = df_sector.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            df_sector["ImpactScore"] = 0.5  # neutral score if no numeric data
            scored_dfs.append(df_sector)
            continue
        
        X = df_sector[numeric_cols].values

        # Impute missing values (mean imputation).
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(X)
        
        # If there are too few samples to reliably fit the GMM, assign a default score.
        if X_imputed.shape[0] < n_components:
            df_sector["ImpactScore"] = 0.5
            scored_dfs.append(df_sector)
            continue

        # Standardize numeric features.
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)
        
        # Reduce dimensions to one using PCA.
        pca = PCA(n_components=1)
        X_reduced = pca.fit_transform(X_scaled)
        
        # Fit a GMM on the reduced data.
        gmm = GaussianMixture(n_components=n_components, random_state=42)
        gmm.fit(X_reduced)
        
        # Get weighted log probabilities for each component.
        log_probs = gmm._estimate_weighted_log_prob(X_reduced)  # shape: (n_samples, n_components)
        
        # Identify the component with the higher mean (assumed to be "high-impact").
        comp_means = gmm.means_.flatten()
        high_impact_comp = np.argmax(comp_means)
        other_comp = 1 - high_impact_comp  # since there are only 2 components
        
        # Compute the difference in log probabilities.
        diff = log_probs[:, high_impact_comp] - log_probs[:, other_comp]
        
        # Scale the difference by the temperature.
        scaled_diff = diff / temperature
        
        # Pass the scaled difference through a sigmoid to get a continuous score between 0 and 1.
        impact_scores = expit(scaled_diff)
        df_sector["ImpactScore"] = impact_scores
        
        scored_dfs.append(df_sector)
    
    combined_df = pd.concat(scored_dfs, ignore_index=True)
    return combined_df


def compute_weighted_score(df):
    """
    Example weighted scoring function based on selected financial metrics.
    This function computes a 'WeightedScore' on a 0-100 scale.

    In this example, we assume that a diversified set of financial measures
    (e.g., "PE Ratio", "EPS", "ROE") are used. Each measure is normalized to a 0-1 scale,
    weighted, and then the weighted sum is multiplied by 100.

    Adjust the features, weights, and scaling as necessary to match your stock_gmm_analysis.py logic.
    
    Parameters:
      df: DataFrame with stock data.
      
    Returns:
      A DataFrame with columns "Symbol" and "WeightedScore".
    """
    # Define the features to use and their corresponding weights.
    features = ["PE Ratio", "EPS", "ROE"]
    weights = [0.3, 0.4, 0.3]  # Weights should sum to 1
    
    # Check that the necessary columns exist.
    for col in features:
        if col not in df.columns:
            print(f"Warning: {col} column not found in data.")
    
    df_weighted = df.copy()
    
    # Impute missing values for the selected features.
    imputer = SimpleImputer(strategy='mean')
    df_weighted[features] = imputer.fit_transform(df_weighted[features])
    
    # Normalize the features to a 0-1 range.
    scaler = MinMaxScaler()
    norm_feature_names = [f"{col}_norm" for col in features]
    df_weighted[norm_feature_names] = scaler.fit_transform(df_weighted[features])
    
    # Compute the weighted score.
    df_weighted["WeightedScore"] = (weights[0] * df_weighted[f"{features[0]}_norm"] +
                                    weights[1] * df_weighted[f"{features[1]}_norm"] +
                                    weights[2] * df_weighted[f"{features[2]}_norm"]) * 100
    
    # Return only the necessary columns.
    return df_weighted[["Symbol", "WeightedScore"]]


def main():
    input_csv = "stock_features.csv"  # Update this path if needed
    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        print("Error reading CSV:", e)
        return
    
    # Compute the GMM-based impact scores.
    df_impact = compute_impact_scores(df, sector_col="Sector & Industry", n_components=2, temperature=5.0)
    
    # Compute the weighted score from your other model.
    df_weighted = compute_weighted_score(df)
    
    # Both models must have a "Symbol" column to merge on.
    if "Symbol" not in df_impact.columns or "Symbol" not in df_weighted.columns:
        print("Error: 'Symbol' column missing in the data.")
        return
    
    # Merge the two scores on "Symbol".
    merged_df = pd.merge(df_impact, df_weighted, on="Symbol", how="inner")
    
    # Compute the final combined score:
    # 75% from the weighted score (0-100 scale) and 25% from the impact score (scaled to 0-100).
    merged_df["FinalScore"] = (0.75 * merged_df["WeightedScore"]) + (0.25 * merged_df["ImpactScore"] * 100)
    
    # Multiply the score by 1.5 and cap it at 99.
    merged_df["FinalScore"] = (merged_df["FinalScore"] * 1.8).clip(upper=99)
    
    # ======================================
    # Optionally, filter by a list of tickers you want to review.
    selected_tickers = ["ASML", "GOOGL", "DAL", "NVDA", "JPM", "NE", "O", "MU", "TSM", "RYCEY", "UAL", "ISRG"]  # Change these as needed
    filtered_df = merged_df[merged_df["Symbol"].isin(selected_tickers)]
    
    # Print the final scores for the selected stocks.
    print("\nFinal Combined Scores for Selected Stocks:")
    print(filtered_df[["Symbol", "Sector & Industry", "WeightedScore", "ImpactScore", "FinalScore"]])
    
    # Plot the final scores.
    plt.figure(figsize=(10, 6))
    plt.scatter(filtered_df["Symbol"], filtered_df["FinalScore"], s=100, alpha=0.8)
    plt.xlabel("Stock Symbol")
    plt.ylabel("Final Combined Score (0-100)")
    plt.title("Final Combined Scores for Selected Stocks")
    plt.xticks(rotation=45)
    plt.ylim(0, 100)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
