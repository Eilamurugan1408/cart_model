from flask import Flask, request, jsonify, send_file
import pickle, json
import numpy as np

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)
model    = bundle["model"]
encoder  = bundle["encoder"]
features = bundle["features"]

with open("results.json") as f:
    results = json.load(f)

@app.route("/")
def dashboard():
    return send_file("cart_dashboard.html")

@app.route("/api/results")
def api_results():
    return jsonify(results)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    try:
        row = np.array([[
            data.get("video_completion", 50),
            data.get("quiz_avg",         50),
            data.get("login_freq",        3),
            data.get("assignment_rate",  70),
            data.get("forum_posts",       5),
            data.get("attendance",       80),
            data.get("time_on_platform",120),
        ]])
        pred  = model.predict(row)[0]
        proba = model.predict_proba(row)[0]
        label = encoder.inverse_transform([pred])[0]
        conf  = round(float(max(proba)) * 100, 1)
        return jsonify({"class": label, "confidence": conf, "probabilities": dict(zip(encoder.classes_, [round(float(p)*100,1) for p in proba]))})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/students")
def api_students():
    import pandas as pd
    df = pd.read_csv("students.csv")
    df["predicted"] = encoder.inverse_transform(model.predict(df[features]))
    df["confidence"] = [round(float(max(p))*100,1) for p in model.predict_proba(df[features])]
    flagged = df[df["predicted"].isin(["At-risk","Disengaged"])].copy()
    return jsonify(flagged.head(20).to_dict(orient="records"))

if __name__ == "__main__":
    print("\n CART Dashboard running at: http://127.0.0.1:5000\n")
    app.run(debug=True)
