from sklearn.datasets import load_wine
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Literal


def load_wine_dataset(as_frame: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load the Wine dataset and separate features and target.
    
    Returns:
        X: DataFrame or array of features
        y: Series or array of target labels
    """
    wine = load_wine(as_frame=as_frame)
    if as_frame:
        return wine.data, wine.target
    else:
        return pd.DataFrame(wine.data, columns=wine.feature_names), pd.Series(wine.target)


def get_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute central tendency and dispersion statistics for all numeric columns.
    
    Returns:
        DataFrame with statistics (mean, median, mode, std, variance, range, IQR, min, max)
    """
    stats = pd.DataFrame({
        'Mean':     df.mean(numeric_only=True).round(3),
        'Median':   df.median(numeric_only=True).round(3),
        'Mode':     df.mode(numeric_only=True).iloc[0].round(3),
        'Std':      df.std(numeric_only=True).round(3),
        'Variance': df.var(numeric_only=True).round(3),
        'Range':    (df.max(numeric_only=True) - df.min(numeric_only=True)).round(3),
        'IQR':      (df.quantile(0.75, numeric_only=True) - df.quantile(0.25, numeric_only=True)).round(3),
        'Min':      df.min(numeric_only=True).round(3),
        'Max':      df.max(numeric_only=True).round(3),
    })
    return stats


def clean_wine_features(
    df: pd.DataFrame,
    handle_outliers: Literal['none', 'winsorize', 'clip_iqr'] = 'none',
    winsorize_limits: Tuple[float, float] = (0.01, 0.01)
) -> pd.DataFrame:
    """
    Clean the features DataFrame of the Wine dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Features DataFrame (no target column)
    handle_outliers : {'none', 'winsorize', 'clip_iqr'}
        Strategy for handling outliers
    winsorize_limits : tuple[float, float]
        Lower and upper quantile limits for winsorization
    
    Returns:
    --------
    Cleaned DataFrame (copy)
    """
    df_clean = df.copy()
    feature_cols = df_clean.columns.tolist()

    # 1. Missing values
    missing_count = df_clean.isnull().sum().sum()
    if missing_count > 0:
        print(f"Found {missing_count} missing values → filling with median")
        df_clean = df_clean.fillna(df_clean.median(numeric_only=True))
    else:
        print("No missing values found.")

    # 2. Duplicates
    dup_count = df_clean.duplicated().sum()
    if dup_count > 0:
        print(f"Removing {dup_count} duplicate rows")
        df_clean = df_clean.drop_duplicates()
    else:
        print("No duplicate rows found.")

    # 3. Outlier handling
    if handle_outliers == 'winsorize':
        print(f"Applying winsorization (limits={winsorize_limits})")
        for col in feature_cols:
            lower, upper = df_clean[col].quantile([winsorize_limits[0], 1 - winsorize_limits[1]])
            df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)

    elif handle_outliers == 'clip_iqr':
        print("Clipping outliers using 1.5 × IQR rule")
        Q1 = df_clean.quantile(0.25)
        Q3 = df_clean.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_clean = df_clean.clip(lower=lower_bound, upper=upper_bound, axis=1)

    print(f"Cleaned shape: {df_clean.shape}")
    return df_clean


# ─────────────────────────────────────────────
#          Main execution / demonstration
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Load data
    df_features, df_target = load_wine_dataset(as_frame=True)

    # Basic info
    print("Dataset shape (features):", df_features.shape)
    print("Target distribution:\n", df_target.value_counts(), "\n")

    # Descriptive statistics
    print("Descriptive Statistics:")
    print(get_descriptive_stats(df_features))
    print()

    # Clean the features
    df_cleaned = clean_wine_features(
        df_features,
        handle_outliers='none',           # change to 'winsorize' or 'clip_iqr' if desired
        winsorize_limits=(0.01, 0.01)
    )

    # Optional: compare before & after
    if not df_cleaned.equals(df_features):
        print("\nOutlier treatment applied — some values were modified.")
    else:
        print("\nNo changes were made (outliers kept as-is).")

    # You can now use df_cleaned for further analysis / modeling
    # Example:
    # from sklearn.preprocessing import StandardScaler
    # X_scaled = StandardScaler().fit_transform(df_cleaned)