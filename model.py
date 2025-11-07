import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sn
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import jaccard_score, confusion_matrix, classification_report
from warnings import filterwarnings

filterwarnings('ignore')

#  Load and clean dataset
def load_data(filepath):
    df = pd.read_csv(filepath)
    df.drop(['education'], axis=1, inplace=True)
    df.rename(columns={'male': 'Sex_male'}, inplace=True)
    df.dropna(inplace=True)
    return df

# Visualize CHD distribution
def plot_chd_distribution(df):
    plt.figure(figsize=(7, 5))
    sn.countplot(x='TenYearCHD', data=df, palette="BuGn_r")
    plt.title("Heart Disease Distribution")
    plt.xlabel("TenYearCHD (0 = No, 1 = Yes)")
    plt.ylabel("Count")
    plt.show()

# Normalize and split data
def preprocess_data(df):
    X = np.asarray(df[['age', 'Sex_male', 'cigsPerDay', 'totChol', 'sysBP', 'glucose']])
    y = np.asarray(df['TenYearCHD'])
    X = preprocessing.StandardScaler().fit(X).transform(X)
    return train_test_split(X, y, test_size=0.3, random_state=4)

# Train models
def train_models(X_train, y_train):
    logreg = LogisticRegression()
    logreg.fit(X_train, y_train)
    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)
    return logreg, rf

# Evaluate models
def evaluate_models(logreg, rf, X_test, y_test):
    y_pred = logreg.predict(X_test)
    print("\n🔹 Logistic Regression Accuracy (Jaccard):", jaccard_score(y_test, y_pred))
    print("🔹 Random Forest Accuracy:", rf.score(X_test, y_test) * 100)

    cm = confusion_matrix(y_test, y_pred)
    conf_matrix = pd.DataFrame(data=cm,
                               columns=['Predicted:0', 'Predicted:1'],
                               index=['Actual:0', 'Actual:1'])

    import os
    os.makedirs("images", exist_ok=True)
    plt.figure(figsize=(8, 5))
    sn.heatmap(conf_matrix, annot=True, fmt='d', cmap="Greens")
    plt.title("Confusion Matrix")
    plt.savefig("images/confusion_matrix.png")  # ✅ Saves safely
    plt.show()

# Main execution
if __name__ == "__main__":
    filepath = "framingham.csv"  # Make sure this file is in the same folder
    df = load_data(filepath)
    print(df.head(), df.shape)
    print(df['TenYearCHD'].value_counts())

    plot_chd_distribution(df)
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print("Train set:", X_train.shape, y_train.shape)
    print("Test set:", X_test.shape, y_test.shape)

    logreg, rf = train_models(X_train, y_train)
    evaluate_models(logreg, rf, X_test, y_test)
