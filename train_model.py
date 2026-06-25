import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import xgboost as xgb
import joblib


# ---------------------------------
# LOAD DATASET
# ---------------------------------

print("Loading dataset...")

df = pd.read_csv("data/crime_clean.csv")


# ---------------------------------
# ENCODE CATEGORICAL VARIABLES
# ---------------------------------

le_state = LabelEncoder()
le_district = LabelEncoder()
le_target = LabelEncoder()

df["State"] = le_state.fit_transform(df["State"])
df["District"] = le_district.fit_transform(df["District"])
df["Crime_Level"] = le_target.fit_transform(df["Crime_Level"])


# ---------------------------------
# FEATURE / TARGET
# ---------------------------------

X = df.drop(["Crime_Level", "Total_Crime"], axis=1)
y = df["Crime_Level"]


# ---------------------------------
# TRAIN TEST SPLIT
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# ---------------------------------
# MODELS
# ---------------------------------

models = {

"Decision Tree": DecisionTreeClassifier(),
"Random Forest": RandomForestClassifier(),
"SVM": SVC(),
"XGBoost": xgb.XGBClassifier()

}

results = {}


# ---------------------------------
# TRAIN MODELS
# ---------------------------------

for name,model in models.items():

    print("\n================================")
    print("Dataset Loaded Successfully")
    print("Dataset Shape:", df.shape)
    print("Training Samples:", X_train.shape)
    print("Testing Samples:", X_test.shape)
    print("================================\n")
    

    model.fit(X_train,y_train)

    print("Model training completed")

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test,y_pred)

    print("Accuracy:", acc)

    results[name] = acc
    print(name, "Accuracy:", acc)


# ---------------------------------
# SELECT BEST MODEL
# ---------------------------------

best_model_name = max(results, key=results.get)

print("\nBest Model:", best_model_name)
print("Best Accuracy:", results[best_model_name])

best_model = models[best_model_name]


# ---------------------------------
# SAVE MODEL
# ---------------------------------
os.makedirs("model", exist_ok=True)
joblib.dump(best_model, "model/crime_model.pkl")

print("Model saved successfully")