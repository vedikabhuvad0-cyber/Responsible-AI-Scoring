
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    false_positive_rate,
    false_negative_rate,
    demographic_parity_difference,
    equalized_odds_difference
)


DATA_FILE = "test_predictions.csv"

st.set_page_config(
    page_title="Responsible AI Fairness Dashboard",
    page_icon="⚖️",
    layout="wide"
)

st.title("Responsible AI - Bias Monitoring Dashboard")
st.write(
    "Monitor credit model performance across age, gender and race groups."
)

st.warning(
    "Educational demonstration using synthetic data. "
    "These metrics do not establish legal or regulatory fairness."
)


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE)

    required = [
        "age", "gender", "race",
        "actual_default", "predicted_default"
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    return data


try:
    data = load_data()

except Exception as error:
    st.error(f"Could not load dataset: {error}")
    st.stop()


data["age_group"] = pd.cut(
    data["age"],
    bins=[20, 30, 40, 50, 60, 70, 80],
    labels=[
        "21-30", "31-40", "41-50",
        "51-60", "61-70", "71-80"
    ],
    include_lowest=True
)

y_true = data["actual_default"].astype(int)
y_pred = data["predicted_default"].astype(int)

st.subheader("Overall Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Accuracy",
    f"{accuracy_score(y_true, y_pred):.3f}"
)

col2.metric(
    "Precision",
    f"{precision_score(y_true, y_pred, zero_division=0):.3f}"
)

col3.metric(
    "Recall",
    f"{recall_score(y_true, y_pred, zero_division=0):.3f}"
)

col4.metric(
    "F1 Score",
    f"{f1_score(y_true, y_pred, zero_division=0):.3f}"
)

st.divider()

st.subheader("Bias Analysis by Sensitive Attribute")

attribute = st.selectbox(
    "Select Sensitive Attribute",
    ["gender", "race", "age_group"]
)

metrics = {
    "Accuracy": accuracy_score,
    "Precision": lambda y, p: precision_score(
        y, p, zero_division=0
    ),
    "Recall": lambda y, p: recall_score(
        y, p, zero_division=0
    ),
    "F1 Score": lambda y, p: f1_score(
        y, p, zero_division=0
    ),
    "Selection Rate": selection_rate,
    "False Positive Rate": false_positive_rate,
    "False Negative Rate": false_negative_rate
}

sensitive = data[attribute]

valid = sensitive.notna()

metric_frame = MetricFrame(
    metrics=metrics,
    y_true=y_true[valid],
    y_pred=y_pred[valid],
    sensitive_features=sensitive[valid]
)

group_results = (
    metric_frame.by_group
    .rename_axis("Group")
    .reset_index()
)

st.write("Performance Across Groups")
st.dataframe(
    group_results,
    use_container_width=True
)

st.subheader("Selection Rate by Group")

fig, ax = plt.subplots(figsize=(9, 5))

selection_values = metric_frame.by_group[
    "Selection Rate"
]

selection_values.plot(
    kind="bar",
    ax=ax
)

ax.set_ylabel("Selection Rate")
ax.set_xlabel(attribute)
ax.set_title("Predicted Default Rate Across Groups")
ax.tick_params(axis="x", rotation=30)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Fairness Difference Metrics")

col1, col2 = st.columns(2)

dp_difference = demographic_parity_difference(
    y_true[valid],
    y_pred[valid],
    sensitive_features=sensitive[valid]
)

eo_difference = equalized_odds_difference(
    y_true[valid],
    y_pred[valid],
    sensitive_features=sensitive[valid]
)

col1.metric(
    "Demographic Parity Difference",
    f"{dp_difference:.4f}"
)

col2.metric(
    "Equalized Odds Difference",
    f"{eo_difference:.4f}"
)

st.info(
    "Difference metrics measure disparities between groups. "
    "A value closer to zero indicates a smaller measured difference, "
    "but does not by itself prove that a model is fair."
)

st.caption(
    "Data source: test_predictions.csv | "
    "Sensitive attributes are used only for auditing."
)
