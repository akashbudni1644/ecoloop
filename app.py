"""EcoLoop demo: upload a device photo, get hazard advice and a pickup booking;
see a hotspot summary. Run:  python app.py  then open http://127.0.0.1:5000"""
import pandas as pd
from flask import Flask, render_template, request

from model.classify_device import classify
from routing.cluster_pickups import cluster_pickups, summarise

app = Flask(__name__)
RULES = pd.read_csv("data/hazard_rules.csv").set_index("device")
PICKUPS = pd.read_csv("data/sample_pickups.csv")
BOOKINGS = []


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        f = request.files.get("photo")
        label = request.form.get("device") or ""
        conf = None
        if f and f.filename:
            guess, conf = classify(f, f.filename)
            label = label or guess
        label = label if label in RULES.index else "other"
        rule = RULES.loc[label]
        points = {"low": 10, "medium": 20, "high": 30}[rule.hazard]
        BOOKINGS.append({"device": label, "address": request.form.get("address", "")})
        result = dict(device=label, confidence=conf, hazard=rule.hazard,
                      advice=rule.advice, materials=rule.recoverable_materials,
                      points=points, slot=request.form.get("slot", "morning"))
    return render_template("index.html", result=result, devices=list(RULES.index))


@app.route("/dashboard")
def dashboard():
    summary = summarise(cluster_pickups(PICKUPS)).round(4).to_dict("records")
    by_device = PICKUPS.groupby("device")["quantity"].sum().sort_values(ascending=False)
    return render_template("dashboard.html", summary=summary,
                           by_device=by_device.items(), bookings=len(BOOKINGS))


if __name__ == "__main__":
    app.run(debug=True)
