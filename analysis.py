
import pandas as pd
from sklearn.metrics import cohen_kappa_score

INPUT = "labeled.csv"

MAPPING = {
    "extremely negative": "Unsatisfied",
    "negative": "Unsatisfied",
    "neutral": "Cannot Judge",
    "positive": "Satisfied",
    "extremely positive": "Satisfied",
}


def main():
    df = pd.read_csv(INPUT)

    df = df[df["my_label"].notna() & (df["sentiment"] != "ERROR")].copy()
    df["my_label"] = df["my_label"].str.strip()
    df["gemini_label"] = df["sentiment"].str.strip().str.lower().map(MAPPING)

    n = len(df)
    if n == 0:
        print("No rows with both labels yet. Fill in the my_label column first.")
        return

    # Agreement: how often we gave the same label 
    same = df["gemini_label"] == df["my_label"]
    agreement = same.sum() / n
    print(f"Rows compared: {n}")
    print(f"Agreement: {same.sum()}/{n} = {agreement:.0%}")   
    
    # Cohen's kappa: agreement adjusted for luck (1 = perfect, 0 = no better than luck) 
    kappa = cohen_kappa_score(df["my_label"], df["gemini_label"])
    if pd.isna(kappa):
        print("Kappa: can't compute (we both used only one label)")
    else:
        print(f"Kappa: {kappa:.2f}  (rough: this sample is very small)")

    # Label counts 
    print("\nMy labels:")
    print(df["my_label"].value_counts().to_string())
    print("\nGemini labels (mapped):")
    print(df["gemini_label"].value_counts().to_string())

    # Disagreements to write about 
    diff = df[~same]
    print(f"\nDisagreements ({len(diff)}):")
    for _, row in diff.iterrows():
        msg = str(row["message"]).replace("\n", " ")[:100]
        print(f"- me: {row['my_label']:<13} gemini: {row['sentiment']:<18} | {msg}")
        print(f"  gemini's reason: {row['reason']}")


if __name__ == "__main__":
    main()