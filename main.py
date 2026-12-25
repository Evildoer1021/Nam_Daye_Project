import os
import pandas as pd
from pathlib import Path

from load_devgpt import flatten, sample
from label_sentiment import label
from dotenv import load_dotenv

load_dotenv()

PATH = "test.json"        # your one DevGPT JSON file
SAMPLE_SIZE = 30          # start small; raise once the labels look right
OUTPUT = "labeled.csv"




def main():
    df = flatten(PATH)
    df = df.drop_duplicates(subset=["conv_url", "turn"])
    print(f"loaded {len(df)} follow-up messages")

    rows = sample(df, SAMPLE_SIZE)

    rows.to_csv('to_label.csv')

    # skip rows already labeled in a previous run
    if os.path.exists(OUTPUT):
        done = set(pd.read_csv(OUTPUT)["row_id"])  
    else:
        done = set()

    for i, (row_id, row) in enumerate(rows.iterrows()):
        if row_id in done:
            continue

        result = label(row["message"])

        out = row.to_dict()
        out["row_id"] = row_id
        out["sentiment"] = result.sentiment if result else "ERROR"
        out["reason"] = result.reason if result else ""

        
        pd.DataFrame([out]).to_csv(OUTPUT, mode="a", index=False,
                                   header=not os.path.exists(OUTPUT))
        print(f"{i + 1}/{len(rows)}  {out['sentiment']:<20} {str(row['message'])[:60]!r}")


if __name__ == "__main__":
    main()
