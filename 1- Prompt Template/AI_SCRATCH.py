import streamlit as st  # GUI
from sklearn.datasets import load_digits  # Load digits
from sklearn.neural_network import MLPClassifier

# Classify the input
st.title("Handwritten Digit Recognition Detector")

X, y = load_digits(return_X_y=True)  # Load data

model = MLPClassifier(max_iter=1000)  # Create model

model.fit(X[:1500], y[:1500])  # Train model

st.metric(
    "Accuracy",
    f"{model.score(X[1500:], y[1500:]) * 100:.0f}%"
)

i = st.slider("Select a digit to test", 1500, 1796)
# Select the digit

st.image(X[i].reshape(8, 8), width=200,clamp=True)  # Show digit

st.success(
    f"AI says: {model.predict(X[i].reshape(1, -1))[0]} "
    f"| Actual: {y[i]}"
)  # Show prediction