import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import resample

# ===================== LOAD DATA =====================
print("\nLoading datasets...\n")

# -------- DATASET 1 (Original Food Dataset) --------
df1 = pd.read_csv("data/data_1/northveg_cleaned.csv")
df2 = pd.read_csv("data/data_1/northnonveg_cleaned (1).csv")
df3 = pd.read_csv("data/data_1/southveg_cleaned.csv")
df4 = pd.read_csv("data/data_1/southnonveg_cleaned.csv")

df1["Season"] = "All"
df2["Season"] = "All"
df3["Season"] = "All"
df4["Season"] = "All"

# -------- DATASET 2 (Seasonal Pregnancy Diet Dataset) --------

# MONSOON
monsoon = pd.read_csv("data/data_3/monsoon_diet_pregnant_women.csv")

if "Item" in monsoon.columns:
    monsoon = monsoon.rename(columns={"Item": "Food"})
elif "Specific Foods" in monsoon.columns:
    monsoon = monsoon.rename(columns={"Specific Foods": "Food"})
elif "Food" not in monsoon.columns:
    monsoon["Food"] = ""

if "Category" in monsoon.columns:
    monsoon = monsoon.rename(columns={"Category": "Food Type"})
elif "Food Category" in monsoon.columns:
    monsoon = monsoon.rename(columns={"Food Category": "Food Type"})
elif "Food Type" not in monsoon.columns:
    monsoon["Food Type"] = "Seasonal"

monsoon["Meal Type"] = "Snack"
monsoon["Season"] = "Monsoon"

# SUMMER
summer = pd.read_csv("data/data_3/summer_pregnancy_diet.csv")

if "Food / Drink" in summer.columns:
    summer = summer.rename(columns={"Food / Drink": "Food"})
elif "Item" in summer.columns:
    summer = summer.rename(columns={"Item": "Food"})
elif "Specific Foods" in summer.columns:
    summer = summer.rename(columns={"Specific Foods": "Food"})
elif "Food" not in summer.columns:
    summer["Food"] = ""

if "Category" in summer.columns:
    summer = summer.rename(columns={"Category": "Food Type"})
elif "Food Category" in summer.columns:
    summer = summer.rename(columns={"Food Category": "Food Type"})
elif "Food Type" not in summer.columns:
    summer["Food Type"] = "Seasonal"

summer["Meal Type"] = "Snack"
summer["Season"] = "Summer"

# WINTER
winter = pd.read_csv("data/data_3/Winter_Pregnancy_Diet.csv")

if "Specific Foods (Winter)" in winter.columns:
    winter = winter.rename(columns={"Specific Foods (Winter)": "Food"})
elif "Specific Foods" in winter.columns:
    winter = winter.rename(columns={"Specific Foods": "Food"})
elif "Item" in winter.columns:
    winter = winter.rename(columns={"Item": "Food"})
elif "Food" not in winter.columns:
    winter["Food"] = ""

if "Food Category" in winter.columns:
    winter = winter.rename(columns={"Food Category": "Food Type"})
elif "Category" in winter.columns:
    winter = winter.rename(columns={"Category": "Food Type"})
elif "Food Type" not in winter.columns:
    winter["Food Type"] = "Seasonal"

winter["Meal Type"] = "Snack"
winter["Season"] = "Winter"

# Select required columns
monsoon = monsoon[["Food","Food Type","Meal Type","Season"]]
summer = summer[["Food","Food Type","Meal Type","Season"]]
winter = winter[["Food","Food Type","Meal Type","Season"]]

df1 = df1[["Food","Food Type","Meal Type","Season"]]
df2 = df2[["Food","Food Type","Meal Type","Season"]]
df3 = df3[["Food","Food Type","Meal Type","Season"]]
df4 = df4[["Food","Food Type","Meal Type","Season"]]

# -------- MERGE DATASETS --------
data = pd.concat(
    [df1,df2,df3,df4,monsoon,summer,winter],
    ignore_index=True
)

print("Initial Dataset Shape:",data.shape)

# ===================== CLEAN DATA =====================
data = data.dropna()
data = data[data["Meal Type"]!="Meal Type"]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

data["Food"] = data["Food"].apply(clean_text)

food_counts = data["Food"].value_counts()
data = data[data["Food"].isin(food_counts[food_counts > 2].index)]

meal_counts = data["Meal Type"].value_counts()
data = data[data["Meal Type"].isin(meal_counts[meal_counts >= 5].index)]

print("\nCleaned Dataset Shape:",data.shape)

# ===================== BALANCE DATA =====================
print("\nBalancing classes...\n")

max_size = data["Meal Type"].value_counts().max()
balanced = []

for label in data["Meal Type"].unique():
    subset = data[data["Meal Type"] == label]

    subset_resampled = resample(
        subset,
        replace=True,
        n_samples=max_size,
        random_state=42
    )

    balanced.append(subset_resampled)

data = pd.concat(balanced)

print("Balanced Dataset Shape:",data.shape)

print("\nMeal Distribution\n")
print(data["Meal Type"].value_counts())

# ===================== FEATURES =====================
X = data[["Food","Food Type","Season"]]
y = data["Meal Type"]

# ===================== TRAIN TEST SPLIT =====================
X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ===================== TF-IDF + ONE HOT =====================
preprocessor = ColumnTransformer(
    transformers=[

        ("word_tfidf",
         TfidfVectorizer(
             analyzer="word",
             ngram_range=(1,5),
             max_features=25000,
             stop_words="english",
             sublinear_tf=True,
             min_df=2,
             max_df=0.9
         ),
         "Food"
        ),

        ("char_tfidf",
         TfidfVectorizer(
             analyzer="char_wb",
             ngram_range=(3,6),
             max_features=12000
         ),
         "Food"
        ),

        ("food_type",
         OneHotEncoder(handle_unknown="ignore"),
         ["Food Type"]
        ),

        ("season",
         OneHotEncoder(handle_unknown="ignore"),
         ["Season"]
        )
    ]
)

print("\nGenerating TF-IDF features...\n")

X_train_features = normalize(preprocessor.fit_transform(X_train))
X_test_features = normalize(preprocessor.transform(X_test))

# ===================== MODEL =====================
print("\nTraining Models...\n")

lr = LogisticRegression(
    max_iter=12000,
    C=6.0,
    solver="lbfgs",
    class_weight="balanced"
)

svm = LinearSVC(
    C=5.0,
    max_iter=12000,
    class_weight="balanced"
)

ensemble = VotingClassifier(
    estimators=[
        ("lr",lr),
        ("svm",svm)
    ],
    voting="hard"
)

# ===================== TRAIN =====================
ensemble.fit(X_train_features,y_train)

# ===================== PREDICT =====================
train_pred = ensemble.predict(X_train_features)
test_pred = ensemble.predict(X_test_features)

# ===================== RESULTS =====================
print("\n===== MODEL RESULTS =====\n")

print("Training Accuracy:",
      round(accuracy_score(y_train,train_pred)*100,2),
      "%")

print("Test Accuracy:",
      round(accuracy_score(y_test,test_pred)*100,2),
      "%")

print("\n--- Classification Report ---\n")
print(classification_report(y_test,test_pred))

print("\n--- Confusion Matrix ---\n")
print(confusion_matrix(y_test,test_pred))

# ===================== CROSS VALIDATION =====================
print("\nRunning Cross Validation...\n")

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    ensemble,
    X_train_features,
    y_train,
    cv=cv
)

print("Cross Validation Accuracy:",
      round(scores.mean()*100,2),
      "%")

# ===================== SAMPLE PREDICTIONS =====================
print("\n===== RECOMMENDED FOODS (Sample Predictions) =====\n")

sample = X_test.head(10)
pred = ensemble.predict(X_test_features[:10])

recommend_df = sample.copy()
recommend_df["Predicted Meal Type"] = pred

print(recommend_df)

# ===================== TOP FOODS BY MEAL TYPE =====================
print("\n===== TOP FOODS BY MEAL TYPE =====\n")

top_foods = data.groupby("Meal Type")["Food"]\
.value_counts()\
.groupby(level=0)\
.head(5)

print(top_foods)

# ===================== SEASONAL FOODS =====================
print("\n===== TOP FOODS BY SEASON =====\n")

season_foods = data.groupby("Season")["Food"]\
.value_counts()\
.groupby(level=0)\
.head(5)

print(season_foods)

print("\nModel Evaluation Complete\n")