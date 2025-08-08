import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("Student performance/Student_Performance.csv")  # replace with your file path
    return df

df = load_data()

st.title("📊 Student Performance Dashboard")

# Data Preview
st.subheader("Dataset Preview")
st.write(df.head())

# Summary Statistics
st.subheader("Summary Statistics")
st.write(df.describe())

# Filter Data
st.sidebar.header("Filter Options")
activity_filter = st.sidebar.selectbox(
    "Extracurricular Activities", 
    options=["All"] + df["Extracurricular Activities"].unique().tolist()
)
if activity_filter != "All":
    df = df[df["Extracurricular Activities"] == activity_filter]

# Visualization
st.subheader("Correlation Heatmap")
fig, ax = plt.subplots()
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

st.subheader("Hours Studied vs Performance")
fig, ax = plt.subplots()
sns.scatterplot(data=df, x="Hours Studied", y="Performance Index", hue="Extracurricular Activities", ax=ax)
st.pyplot(fig)

# Machine Learning Model
st.subheader("📈 Performance Prediction Model")
# Convert categorical to numeric
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop("Performance Index", axis=1)
y = df_encoded["Performance Index"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.write(f"**R² Score:** {r2_score(y_test, y_pred):.2f}")
st.write(f"**RMSE:** {mean_squared_error(y_test, y_pred, squared=False):.2f}")

# Predict from user input
st.subheader("🔮 Predict Performance Index")
hours = st.number_input("Hours Studied", min_value=0)
score = st.number_input("Previous Scores", min_value=0)
activity = st.selectbox("Extracurricular Activities", ["Yes", "No"])
sleep = st.number_input("Sleep Hours", min_value=0)
papers = st.number_input("Sample Question Papers Practiced", min_value=0)

if st.button("Predict"):
    activity_val = 1 if activity == "Yes" else 0
    input_df = pd.DataFrame([[hours, score, sleep, papers, activity_val]],
                            columns=["Hours Studied", "Previous Scores", "Sleep Hours", "Sample Question Papers Practiced", "Extracurricular Activities_Yes"])
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Performance Index: {prediction:.2f}")
