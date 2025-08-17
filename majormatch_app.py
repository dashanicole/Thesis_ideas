import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# --------------------------
# 1. Sample Training Data
# --------------------------
data = {
    'Math': [85, 70, 90, 60, 95, 65, 75, 88, 55, 92],
    'Programming': [88, 65, 95, 55, 97, 60, 72, 85, 58, 93],
    'Communication': [70, 80, 65, 85, 60, 90, 75, 68, 88, 62],
    'ProblemSolving': [90, 60, 95, 55, 98, 65, 70, 87, 58, 96],
    'Creativity': [60, 85, 65, 90, 55, 88, 72, 62, 86, 58],
    'Major': [1, 0, 1, 0, 1, 0, 0, 1, 0, 1]  
    # 1 = CS, 0 = IT
}

df = pd.DataFrame(data)

X = df.drop('Major', axis=1)
y = df['Major']

# Train Decision Tree
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# --------------------------
# 2. Streamlit UI
# --------------------------
st.title("🎓 MajorMatch: AI Major Predictor")
st.write("An AI-based system to help students choose between **Information Technology (IT)** and **Computer Science (CS)**.")

# Input sliders
math = st.slider("Math Grade", 50, 100, 75)
prog = st.slider("Programming Grade", 50, 100, 75)
comm = st.slider("Communication Grade", 50, 100, 75)
prob = st.slider("Problem Solving Skill (0-100)", 50, 100, 75)
crea = st.slider("Creativity Skill (0-100)", 50, 100, 75)

# Predict button
if st.button("Predict Major"):
    new_student = [[math, prog, comm, prob, crea]]
    prediction = model.predict(new_student)
    probability = model.predict_proba(new_student)

    major = "Computer Science (CS)" if prediction[0] == 1 else "Information Technology (IT)"
    st.success(f"✅ Recommended Major: **{major}**")

    st.write("### Probability Scores")
    st.write(f"IT: {probability[0][0]*100:.2f}% | CS: {probability[0][1]*100:.2f}%")
