from model.trainer import train_model
from flask import Flask, render_template, request, redirect, url_for, session

app = Flask(__name__)

# secret key for session
app.secret_key = "crime_secret_key"


# ----------------------
# Home Page
# ----------------------
@app.route("/")
def home():
    return render_template("home.html")


# ----------------------
# Login
# ----------------------
@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "admin123":

            session["admin"] = username

            return redirect(url_for("dashboard"))

    return render_template("login.html")


# ----------------------
# Dashboard
# ----------------------
@app.route("/dashboard")
def dashboard():

    if "admin" not in session:
        return redirect(url_for("login"))

    return render_template("dashboard.html")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb
import joblib
import os


from model.trainer import train_model

@app.route("/train", methods=["GET","POST"])
def train():

    if request.method == "POST":

        file = request.files["dataset"]

        filepath = "data/" + file.filename

        file.save(filepath)

        results, best = train_model(filepath)

        return render_template(
            "training_result.html",
            results=results,
            best=best
        )

    return render_template("train.html")
#---------------accuracy-----
@app.route("/accuracy")
def accuracy():

    # sample accuracy values (later we will load from training results)
    results = {
        "Decision Tree": 0.868,
        "Random Forest": 0.923,
        "SVM": 0.797,
        "XGBoost": 0.927
    }

    best = max(results, key=results.get)

    return render_template(
        "accuracy.html",
        results=results,
        best=best
    )

#----trend---------------
@app.route("/trend", methods=["GET", "POST"])
def trend():

    df = pd.read_csv("data/crime_clean.csv")

    states = sorted(df["State"].unique())

    crime_types = [
        "Murder","Attempt_Murder","Rape","Kidnapping",
        "Dacoity","Robbery","Burglary","Theft",
        "Riots","Dowry_Deaths"
    ]

    districts = []
    years = []
    values = []

    selected_state = None
    selected_district = None
    selected_crime = None

    if request.method == "POST":

        selected_state = request.form.get("state")
        selected_district = request.form.get("district")
        selected_crime = request.form.get("crime")

        # Load districts after state selection
        if selected_state:
            districts = sorted(
                df[df["State"] == selected_state]["District"].unique()
            )

        # Only analyze if district selected
        if selected_district and selected_crime:

            data = df[
                (df["State"] == selected_state) &
                (df["District"] == selected_district)
            ]

            trend = data.groupby("Year")[selected_crime].sum()

            years = [int(y) for y in trend.index]
            values = [int(v) for v in trend.values]

    return render_template(
        "trend.html",
        states=states,
        districts=districts,
        crimes=crime_types,
        years=years,
        values=values,
        selected_state=selected_state,
        selected_district=selected_district,
        selected_crime=selected_crime
    )
#-----------hotspots----------
@app.route("/hotspots")
def hotspots():

    df = pd.read_csv("data/crime_clean.csv")

    crime_columns = [
        "Murder","Attempt_Murder","Rape","Kidnapping",
        "Dacoity","Robbery","Burglary","Theft",
        "Riots","Dowry_Deaths"
    ]

    # total crimes column
    df["Total"] = df[crime_columns].sum(axis=1)

    # top states
    state_data = (
        df.groupby("State")["Total"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    # top districts
    district_data = (
        df.groupby("District")["Total"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    # crime type totals
    crime_data = df[crime_columns].sum().sort_values(ascending=False)

    states = list(state_data.index)
    state_values = [int(v) for v in state_data.values]

    districts = list(district_data.index)
    district_values = [int(v) for v in district_data.values]

    crimes = list(crime_data.index)
    crime_values = [int(v) for v in crime_data.values]

    return render_template(
        "hotspots.html",
        states=states,
        state_values=state_values,
        districts=districts,
        district_values=district_values,
        crimes=crimes,
        crime_values=crime_values
    )

#-----preddict-------
@app.route("/predict", methods=["GET","POST"])
def predict():

    import pandas as pd
    import joblib

    df = pd.read_csv("data/crime_clean.csv")

    states = sorted(df["State"].unique())
    years = sorted(df["Year"].unique())

    districts = []

    crimes = [
        "Murder","Attempt_Murder","Rape","Kidnapping",
        "Dacoity","Robbery","Burglary","Theft",
        "Riots","Dowry_Deaths"
    ]

    prediction = None
    trend_text = None
    hotspot_text = None
    rank_text = None
    direction_text = None

    if request.method == "POST":

        state = request.form["state"]
        district = request.form["district"]
        crime = request.form["crime"]
        year = int(request.form["year"])

        districts = sorted(df[df["State"] == state]["District"].unique())

        # Load trained model
        model = joblib.load("model/crime_model.pkl")

        # Latest record for selected district
        latest = df[
            (df["State"] == state) &
            (df["District"] == district)
        ].sort_values("Year").iloc[-1]

        # Model expects 13 features
        features = [[
            0,
            0,
            year,
            latest["Murder"],
            latest["Attempt_Murder"],
            latest["Rape"],
            latest["Kidnapping"],
            latest["Dacoity"],
            latest["Robbery"],
            latest["Burglary"],
            latest["Theft"],
            latest["Riots"],
            latest["Dowry_Deaths"]
        ]]

        # Predict
        result = model.predict(features)[0]

        levels = ["Low","Medium","High"]
        prediction = levels[result]

        # ---------------- TREND ANALYSIS ----------------

        data = df[
            (df["State"] == state) &
            (df["District"] == district)
        ].sort_values("Year")

        last5 = data.tail(5)

        first_val = last5[crime].iloc[0]
        last_val = last5[crime].iloc[-1]

        if first_val == 0:
            change = 0
        else:
            change = ((last_val - first_val) / first_val) * 100

        change = round(change,1)

        if change > 1:
            trend_text = f"{crime} cases increased {change}% in last 5 years."
        elif change < -1:
            trend_text = f"{crime} cases decreased {abs(change)}% in last 5 years."
        else:
            trend_text = f"{crime} cases remained stable in last 5 years."

        # ---------------- HOTSPOT ANALYSIS ----------------

        ranking = df.groupby("District")[crime].sum().sort_values(ascending=False)

        top10 = ranking.head(10).index.tolist()

        if district in top10:
            hotspot_text = "District is among Top 10 crime-prone districts."
        else:
            hotspot_text = "District is not in Top 10 hotspots."

        rank = ranking.index.get_loc(district) + 1
        rank_text = f"Top {rank} crime hotspot."

        # ---------------- TREND DIRECTION ----------------

        trend_year = data.groupby("Year")[crime].sum()

        if trend_year.iloc[-1] > trend_year.iloc[0]:
            direction_text = "Increasing crime trend observed."
        else:
            direction_text = "Decreasing crime trend observed."

    return render_template(
        "predict.html",
        states=states,
        districts=districts,
        crimes=crimes,
        years=years,
        prediction=prediction,
        trend_text=trend_text,
        hotspot_text=hotspot_text,
        rank_text=rank_text,
        direction_text=direction_text
    )
#---------district--------
from flask import jsonify

@app.route("/get_districts/<state>")
def get_districts(state):
    import pandas as pd

    df = pd.read_csv("data/crime_clean.csv")

    districts = (
        df[df["State"] == state]["District"]
        .dropna()
        .unique()
        .tolist()
    )

    districts.sort()

    return jsonify(districts)

#---crime analysis----------
@app.route("/analysis", methods=["GET","POST"])
def analysis():

    df = pd.read_csv("data/crime_clean.csv")

    states = sorted(df["State"].unique())

    crimes = [
        "Murder","Attempt_Murder","Rape","Kidnapping",
        "Dacoity","Robbery","Burglary","Theft",
        "Riots","Dowry_Deaths"
    ]

    crime_labels=[]
    crime_values=[]

    year_labels=[]
    year_values=[]

    district_labels=[]
    district_values=[]

    if request.method=="POST":

        state=request.form["state"]

        data=df[df["State"]==state]

        # Crime totals
        totals=data[crimes].sum()

        crime_labels=totals.index.tolist()
        crime_values=totals.values.tolist()

        # Year trend
        year_data=data.groupby("Year")[crimes].sum().sum(axis=1)

        year_labels=year_data.index.tolist()
        year_values=year_data.values.tolist()

        # District comparison
        district_data=data.groupby("District")[crimes].sum().sum(axis=1).sort_values(ascending=False).head(10)

        district_labels=district_data.index.tolist()
        district_values=district_data.values.tolist()

    return render_template(
        "analysis.html",
        states=states,
        crime_labels=crime_labels,
        crime_values=crime_values,
        year_labels=year_labels,
        year_values=year_values,
        district_labels=district_labels,
        district_values=district_values
    )

# ----------------------
# Logout
# ----------------------
@app.route("/logout")
def logout():

    session.pop("admin", None)

    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)