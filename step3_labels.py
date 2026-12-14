import os
import glob
import json
import pandas as pd

PADS_ROOT = os.environ.get("PADS_ROOT", r"D:\pads")
PATIENT_DIR = os.path.join(PADS_ROOT, "patients")
QUESTION_DIR = os.path.join(PADS_ROOT, "questionnaire")
OBSERV_DIR = os.path.join(PADS_ROOT, "movement")
OUT_FILE = "data/labels.csv"

def read_json_files(folder, pattern):
    files = sorted(glob.glob(os.path.join(folder, "**", pattern), recursive=True))
    out = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out

def load_patients():
    df = pd.DataFrame(read_json_files(PATIENT_DIR, "patient_*.json"))
    df["id"] = df["id"].astype(int)
    df = df.set_index("id").sort_index()

    def group(condition):
        if condition == "Healthy":
            return "HC"
        if condition == "Parkinson's":
            return "PD"
        return "DD"
    df["group"] = df["condition"].map(group)

    comment = df["disease_comment"].fillna("")
    raw = comment.str.extract(r"(tremordominant|mixed|hypokinetic-rigid|akinetic-rigid)")[0]
    df["subtype_raw"] = raw
    df["subtype"] = raw.replace({"tremordominant": "tremor",
                                 "hypokinetic-rigid": "rigid",
                                 "akinetic-rigid": "rigid"})
    df.loc[df["group"] != "PD", ["subtype", "subtype_raw"]] = None

    df["dbs"] = comment.str.contains("THS").astype(int)

    df["male"] = (df["gender"] == "male").astype(int)
    df["duration"] = df["age"] - df["age_at_diagnosis"]
    df["family_history"] = df["appearance_in_kinship"].astype(int)
    df["alcohol_improves"] = (df["effect_of_alcohol_on_tremor"] == "Improvement").astype(int)

    keep = ["condition", "group", "subtype", "subtype_raw", "disease_comment", "dbs",
            "male", "age", "duration", "handedness", "family_history", "alcohol_improves"]
    return df[keep]

def load_watch_model():
    rows = {}
    for obs in read_json_files(OBSERV_DIR, "observation_*.json"):
        rows[int(obs["subject_id"])] = obs["device_id"]
    s = pd.Series(rows, name="watch")
    return s.str.replace("Apple Watch ", "", regex=False)

def load_questionnaire():
    rows = []
    for q in read_json_files(QUESTION_DIR, "questionnaire_response_*.json"):
        r = {"id": int(q["subject_id"])}
        for item in q["item"]:
            r[f"Q{item['link_id']}"] = int(bool(item["answer"]))
        rows.append(r)
    return pd.DataFrame(rows).set_index("id").sort_index()

if __name__ == "__main__":
    labels = load_patients()
    labels["watch"] = load_watch_model()
    labels = labels.join(load_questionnaire())
    labels.to_csv(OUT_FILE)
    print(f"Saved {OUT_FILE}: {labels.shape[0]} subjects x {labels.shape[1]} columns\n")

    print("=== Groups ===")
    print(labels["condition"].value_counts().to_string(), "\n")
    print(labels["group"].value_counts().to_string(), "\n")

    print("=== PD subtypes ===")
    print(labels["subtype"].value_counts(dropna=False).to_string(), "\n")

    print("=== Confounds by group ===")
    summary = labels.groupby("group").agg(
        n=("male", "size"),
        male_pct=("male", lambda x: round(100 * x.mean())),
        age_mean=("age", lambda x: round(x.mean(), 1)),
        series3_pct=("watch", lambda x: round(100 * (x == "Series 3").mean())),
        dbs_n=("dbs", "sum"),
    )
    print(summary.to_string(), "\n")

    print("=== Watch model by condition ===")
    print(pd.crosstab(labels["condition"], labels["watch"]).to_string())
