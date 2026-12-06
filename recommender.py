"""SkillFinder - recommendation logic."""
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

MIN_SKILLS = 2
CONFIDENT = 0.6
W_SIM, W_FIELD = 0.8, 0.2   # skill similarity is the main signal, field is a bonus


def load_artifacts():
    model = joblib.load("model/skillfinder_model.joblib")
    encoder = joblib.load("model/skill_encoder.joblib")
    tfidf = joblib.load("model/tfidf.joblib")
    ui_skills = joblib.load("model/ui_skills.joblib")
    data = pd.read_csv("dataset/internship_clean.csv")
    data["skill_list"] = data["Required_Skills"].apply(
        lambda s: [x.strip() for x in str(s).split(",") if x.strip()])
    x_all = tfidf.transform(encoder.transform(data["skill_list"]))
    return model, encoder, tfidf, ui_skills, data, x_all


def recommend(chosen, art, city=None, top_n=5):
    """Return a dict with status 'kurang' | 'kosong' | 'ok'."""
    model, encoder, tfidf, _, data, x_all = art
    known = [s for s in chosen if s in set(encoder.classes_)]
    if len(known) < MIN_SKILLS:
        return {"status": "kurang"}

    raw = encoder.transform([known])
    sims = cosine_similarity(tfidf.transform(raw), x_all)[0]
    if sims.max() == 0:
        return {"status": "kosong"}

    proba = pd.Series(model.predict_proba(raw)[0], index=model.classes_)
    proba = proba.sort_values(ascending=False)
    field, conf = proba.index[0], float(proba.iloc[0])

    d = data.copy()
    d["sim"] = sims
    d["Kecocokan"] = W_SIM * d["sim"] + W_FIELD * (d["Internship_Field"] == field)
    d = d[d["sim"] > 0]                       # drop places with no skill overlap
    if city and city != "Semua kota":
        d = d[d["City"] == city]

    mine = set(known)
    d["Skill cocok"] = d["skill_list"].apply(lambda s: sorted(mine & set(s)))
    d["Perlu dipelajari"] = d["skill_list"].apply(
        lambda s: [x for x in s if x not in mine])
    top = d.sort_values("Kecocokan", ascending=False).head(top_n)

    return {"status": "ok", "field": field, "conf": conf, "proba": proba,
            "confident": conf >= CONFIDENT, "rows": top}