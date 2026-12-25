import json
import pandas as pd

def flatten(path):
    """Turns json file from DevGPT to DataFrame with one row per follow-up message"""
    with open("test.json", mode="r", encoding="utf-8") as file:
        data = json.load(file)

    rows = []
    for source in data["Sources"]:                       
        for share in source.get("ChatgptSharing", []):   
            turns = share.get("Conversations") or []     
            for i in range(1, len(turns)):                # skip first message, not essential feedback when GPT hasn't even responded yet 
                rows.append({
                    "conv_url": share.get("URL"),
                    "source_type": source.get("Type"),
                    "turn": i,
                    "num_turns": len(turns),
                    "prev_answer": turns[i - 1]["Answer"],  # what the developer is reacting to
                    "message": turns[i]["Prompt"],          # the follow-up we'll label
                })
    return pd.DataFrame(rows)


def sample(df, n, seed=67):
    """Same random rows every run (seed), so results are reproducible."""
    return df.sample(min(n, len(df)), random_state=seed)