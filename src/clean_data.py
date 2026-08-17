import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "creditcard.csv"
OUT_PATH = ROOT / "data" / "processed" / "creditcard_clean.csv"


def main():
    df = pd.read_csv(RAW_PATH)

    df["hour_of_day"] = (df["Time"] % 86400) // 3600
    df["day"] = (df["Time"] // 86400).astype(int)
    df["Class"] = df["Class"].astype(int)

    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"Dropped {dropped} exact-duplicate rows")
    print(f"Saved {len(df)} rows x {len(df.columns)} columns -> {OUT_PATH}")
    print(f"Fraud rate: {df['Class'].mean()*100:.4f}% ({df['Class'].sum()} of {len(df)})")


if __name__ == "__main__":
    main()
