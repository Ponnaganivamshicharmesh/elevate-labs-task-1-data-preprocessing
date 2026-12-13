from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def load_and_explore(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print("=== SHAPE ===")
    print(df.shape)
    print("\n=== INFO / DTYPES & NON-NULL COUNTS ===")
    print(df.info())
    print("\n=== MISSING VALUES PER COLUMN ===")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\n=== NUMERIC SUMMARY ===")
    print(df.describe().T[["count", "mean", "std", "min", "50%", "max"]])
    return df


def save_boxplots(df: pd.DataFrame, numeric_cols: list[str], out_dir: Path, suffix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_cols = len(numeric_cols)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 4.5))
    if n_cols == 1:
        axes = [axes]

    for ax, col in zip(axes, numeric_cols):
        sns.boxplot(y=df[col].dropna(), ax=ax)
        ax.set_title(f"{col} ({suffix})")

    plt.tight_layout()
    plt.savefig(out_dir / f"boxplots_{suffix}.png", dpi=150)
    plt.close(fig)


def remove_iqr_outliers(
    df: pd.DataFrame, cols: list[str], factor: float = 1.5
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """Compute IQR bounds on the provided dataframe and filter out rows outside bounds."""
    bounds: dict[str, tuple[float, float]] = {}
    mask = pd.Series(True, index=df.index)

    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        bounds[col] = (float(lower), float(upper))
        mask &= df[col].isna() | ((df[col] >= lower) & (df[col] <= upper))

    return df.loc[mask].copy(), bounds


def engineer_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if {"SibSp", "Parch"}.issubset(out.columns):
        out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
        out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    if "Cabin" in out.columns:
        out["HasCabin"] = out["Cabin"].notna().astype(int)
    return out


def build_preprocessor(numeric_features: list[str], nominal_features: list[str], ordinal_features: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("nom", nominal_pipeline, nominal_features),
            ("ord", ordinal_pipeline, ordinal_features),
        ],
        remainder="drop",
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    csv_path = project_root / "data" / "Titanic-Dataset.csv"
    plots_dir = project_root / "outputs" / "plots"

    # 1. Import & explore
    df = load_and_explore(csv_path)
    df = engineer_basic_features(df)

    # Drop high-cardinality free-text / ID / raw Cabin columns after extracting signal
    drop_cols = [c for c in ["PassengerId", "Name", "Ticket", "Cabin"] if c in df.columns]
    df_clean = df.drop(columns=drop_cols).copy()

    target_col = "Survived"
    outlier_check_cols = [c for c in ["Age", "Fare", "FamilySize"] if c in df_clean.columns]

    # 2. Visualize outliers before removal & apply IQR filtering
    save_boxplots(df_clean, outlier_check_cols, plots_dir, suffix="before_iqr")
    df_filtered, iqr_bounds = remove_iqr_outliers(df_clean, outlier_check_cols, factor=1.5)
    save_boxplots(df_filtered, outlier_check_cols, plots_dir, suffix="after_iqr")

    print("\n=== ROWS BEFORE vs AFTER IQR OUTLIER REMOVAL ===")
    print(f"Before: {len(df_clean)} | After: {len(df_filtered)} | Removed: {len(df_clean) - len(df_filtered)}")
    print("IQR bounds used:", iqr_bounds)

    # 3. Train / test split before fitting encoders & scalers
    X = df_filtered.drop(columns=[target_col])
    y = df_filtered[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Encode categoricals & scale numerical features via ColumnTransformer
    numeric_features = [c for c in ["Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone", "HasCabin"] if c in X_train.columns]
    nominal_features = [c for c in ["Sex", "Embarked"] if c in X_train.columns]
    ordinal_features = [c for c in ["Pclass"] if c in X_train.columns]

    preprocessor = build_preprocessor(numeric_features, nominal_features, ordinal_features)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    print("\n=== PROCESSED FEATURE MATRIX SHAPES ===")
    print("X_train_df:", X_train_df.shape, "| Nulls:", int(X_train_df.isna().sum().sum()))
    print("X_test_df :", X_test_df.shape, "| Nulls:", int(X_test_df.isna().sum().sum()))

    out_dir = project_root / "outputs"
    X_train_df.to_csv(out_dir / "X_train_processed.csv", index=False)
    X_test_df.to_csv(out_dir / "X_test_processed.csv", index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False)
    y_test.to_csv(out_dir / "y_test.csv", index=False)


if __name__ == "__main__":
    main()