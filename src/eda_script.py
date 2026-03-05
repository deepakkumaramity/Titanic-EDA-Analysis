
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/Titanic-Dataset.csv")

print(df.head())
print(df.info())

print("Missing Values")
print(df.isnull().sum())

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Cabin"] = df["Cabin"].fillna("Unknown")

df["Survived"] = df["Survived"].map({0: "No", 1: "Yes"})
df["Pclass"] = df["Pclass"].map({
    1: "First Class",
    2: "Second Class",
    3: "Third Class"
})

df["Deck"] = df["Cabin"].apply(lambda x: x[0] if x != "Unknown" else "Unknown")

plt.figure(figsize=(10,5))
sns.histplot(df["Age"], kde=True)
plt.title("Age Distribution")
plt.show()

plt.figure(figsize=(10,5))
sns.histplot(df["Fare"], kde=True)
plt.title("Fare Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.show()
