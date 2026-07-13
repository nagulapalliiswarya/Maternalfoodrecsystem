import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# load all datasets
files = [
    "data/data_1/northnonveg_cleaned.csv",
    "data/data_1/northveg_cleaned.csv",
    "data/data_1/southnonveg_cleaned.csv",
    "data/data_1/southveg_cleaned.csv"
]

dataframes = [pd.read_csv(f) for f in files]
data = pd.concat(dataframes, ignore_index=True)

# create text feature
data["text"] = (
    data["Meal Type"].astype(str) + " " +
    data["Food"].astype(str) + " " +
    data["Regional Type"].astype(str) + " " +
    data["Food Type"].astype(str)
)

X = data["text"]
y = data["Trimester"]

# encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# text vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X_vector = vectorizer.fit_transform(X)

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vector, y, test_size=0.2, random_state=42
)

# train model
model = LinearSVC()
model.fit(X_train, y_train)

# prediction
y_pred = model.predict(X_test)

# evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("\n===== MODEL EVALUATION =====")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)