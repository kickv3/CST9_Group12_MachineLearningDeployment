"""Streamlit app: Cybersecurity Attack Scenario Classifier (Random Forest).

Run with:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from utils import TEXT_COLS, clean_category, predict_records

BASE = Path(__file__).parent
st.set_page_config(page_title="Attack Scenario Classifier", page_icon="🛡️", layout="wide")

LEFT_FIELDS = [("Title", "line"), ("Attack Type", "line"), ("Scenario Description", 140), ("Attack Steps", 220),
               ("Tools Used", "line")]
RIGHT_FIELDS = [("Target Type", "line"), ("Vulnerability", "line"), ("MITRE Technique", "line"),
                ("Impact", 90), ("Detection Method", 90), ("Solution", 90)]
KEY = lambda col: "field_" + col


# ---------------------------------------------------------------- loading helpers
@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    path = BASE / "model" / "model.joblib"
    if not path.exists():
        st.error("model/model.joblib was not found. Run `python train_model.py` once to create it.")
        st.stop()
    return joblib.load(path)


@st.cache_data
def load_csv(relative_path):
    path = BASE / relative_path
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_meta():
    path = BASE / "model" / "meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def show_table(relative_path, **kwargs):
    table = load_csv(relative_path)
    if table is None:
        st.info(f"{relative_path} is missing. Copy the tables folder exported by the notebook (Section 18.1) next to app.py.")
    else:
        st.dataframe(table, width="stretch", hide_index=True, **kwargs)


def show_image(name, caption=None):
    path = BASE / "figures" / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"figures/{name} is missing. Copy the figures folder exported by the notebook (Section 18.1) next to app.py.")


# ---------------------------------------------------------------- page: classify
def page_classify():
    st.title("Classify an attack scenario")
    st.write("Fill in the scenario details (any field can be left empty) and the model predicts its security category.")
    samples = load_csv("data/sample_records.csv")

    for col in TEXT_COLS:
        st.session_state.setdefault(KEY(col), "")

    def load_example():
        row = samples.sample(1).iloc[0]
        for col in TEXT_COLS:
            st.session_state[KEY(col)] = "" if pd.isna(row[col]) else str(row[col])
        st.session_state["example_label"] = row["Category"]

    def clear_form():
        for col in TEXT_COLS:
            st.session_state[KEY(col)] = ""
        st.session_state.pop("example_label", None)

    b1, b2, _ = st.columns([1, 1, 6])
    if samples is not None:
        b1.button("Load example", on_click=load_example)
    b2.button("Clear", on_click=clear_form)
    if "example_label" in st.session_state:
        st.info(f"Example loaded. Category in the dataset: **{st.session_state['example_label']}**")

    with st.form("scenario_form"):
        left, right = st.columns(2)
        for column, fields in ((left, LEFT_FIELDS), (right, RIGHT_FIELDS)):
            with column:
                for name, kind in fields:
                    if kind == "line":
                        st.text_input(name, key=KEY(name))
                    else:
                        st.text_area(name, height=kind, key=KEY(name))
        submitted = st.form_submit_button("Classify", type="primary")

    if not submitted:
        return
    record = pd.DataFrame([{col: st.session_state[KEY(col)].strip() for col in TEXT_COLS}])
    if not any(record.iloc[0]):
        st.warning("Please fill in at least one field.")
        return
    result = predict_records(load_model(), record).iloc[0]

    st.divider()
    st.subheader("Result")
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"#### {result['Predicted category']}")
    c1.caption("Predicted category")
    c2.metric("Confidence", f"{result['Confidence']:.1%}", help="Share of the trees in the forest that voted for this category.")
    if result["Confidence"] < 0.4:
        st.warning("Low confidence: several categories are close, so check the other candidates below.")
    st.write("**Top 5 categories**")
    for name, prob in result["Top"]:
        st.progress(min(max(prob, 0.0), 1.0), text=f"{name}  ({prob:.1%})")


# ---------------------------------------------------------------- page: batch
def page_batch():
    st.title("Batch prediction")
    st.write("Upload a CSV file with one scenario per row. The columns are named like the dataset "
             "(Title, Attack Type, Scenario Description, ...). Columns that are missing are treated as empty.")
    samples = load_csv("data/sample_records.csv")
    if samples is not None:
        st.download_button("Download a sample file", samples.head(25).to_csv(index=False).encode("utf-8"),
                           "sample_scenarios.csv", "text/csv")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        return
    try:
        data = pd.read_csv(upload)
    except Exception as error:
        st.error(f"The file could not be read: {error}")
        return
    data.columns = data.columns.str.strip()
    if not any(col in data.columns for col in TEXT_COLS):
        st.error("None of the expected columns were found. Expected: " + ", ".join(TEXT_COLS))
        return

    with st.spinner("Predicting..."):
        result = predict_records(load_model(), data)
    output = data.copy()
    output["Predicted category"] = result["Predicted category"]
    output["Confidence"] = result["Confidence"].round(3)

    m1, m2, m3 = st.columns(3)
    m1.metric("Records", f"{len(output):,}")
    m2.metric("Average confidence", f"{output['Confidence'].mean():.1%}")
    if "Category" in data.columns:
        match = (data["Category"].map(clean_category) == output["Predicted category"]).mean()
        m3.metric("Match with the Category column", f"{match:.1%}")
    st.dataframe(output, width="stretch", hide_index=True)
    st.download_button("Download predictions", output.to_csv(index=False).encode("utf-8"),
                       "predictions.csv", "text/csv", type="primary")


# ---------------------------------------------------------------- page: model performance
def page_performance():
    st.title("Model performance")
    comparison = load_csv("tables/model_comparison.csv")
    if comparison is None:
        st.info("tables/model_comparison.csv is missing. Copy the tables and figures folders exported by the "
                "notebook (Section 18.1) next to app.py.")
        return

    config = st.selectbox("Configuration", list(comparison["Config"]), index=1)
    row = comparison[comparison["Config"] == config].iloc[0]
    cols = st.columns(5)
    for col, (label, field) in zip(cols, [("Accuracy", "Test acc"), ("Precision", "Test precision"), ("Recall", "Test recall"),
                                           ("Macro F1", "Test macro F1"), ("AUC", "Test AUC")]):
        col.metric(label, f"{row[field]:.4f}")
    meta = load_meta()
    st.caption("Test-set results (precision and recall are macro averages)."
               + (f" The model running in this app has {meta['trees']} trees." if meta else ""))

    tab1, tab2, tab3, tab4 = st.tabs(["Comparison", "Per category", "Confusion matrix", "Feature importance"])
    with tab1:
        show_table("tables/model_comparison.csv")
        show_image("fig_comparison.png")
        with st.expander("Cross-validation and random search details"):
            show_table("tables/cross_validation_results.csv")
            show_table("tables/random_search_results.csv")
    with tab2:
        st.caption("Reference model (configuration B)")
        per_category = load_csv("tables/per_category_results_reference_model.csv")
        if per_category is not None:
            per_category = per_category.rename(columns={per_category.columns[0]: "Category"})
            st.dataframe(per_category, width="stretch", hide_index=True)
        else:
            show_table("tables/per_category_results_reference_model.csv")
        show_image("fig_per_category_f1.png")
    with tab3:
        st.caption("Reference model (configuration B)")
        show_image("fig_confusion_matrix.png")
        st.write("**Most frequent mistakes**")
        show_table("tables/top_confusions.csv")
    with tab4:
        st.caption("Reference model (configuration B)")
        show_image("fig_feature_importance.png")


# ---------------------------------------------------------------- page: data explorer
def page_data():
    st.title("Data explorer")
    meta = load_meta()
    if meta:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Records after cleaning", f"{meta['records']:,}")
        c2.metric("Categories", meta["categories"])
        c3.metric("Training records", f"{meta['n_train']:,}")
        c4.metric("Test records", f"{meta['n_test']:,}")

    tab1, tab2, tab3 = st.tabs(["Dataset", "Distributions", "Correlations"])
    with tab1:
        st.write("**Data dictionary**")
        show_table("tables/data_dictionary.csv")
        samples = load_csv("data/sample_records.csv")
        if samples is not None:
            st.write("**Sample records**")
            chosen = st.selectbox("Category", ["All"] + sorted(samples["Category"].unique()))
            shown = samples if chosen == "All" else samples[samples["Category"] == chosen]
            st.dataframe(shown, width="stretch", hide_index=True)
    with tab2:
        counts = load_csv("data/category_counts.csv")
        if counts is not None:
            st.write("**Records per category**")
            st.bar_chart(counts.set_index("Category")["Records"], horizontal=True)
        show_image("fig_skewness.png")
        show_image("fig_log_transform.png")
    with tab3:
        show_image("fig_spearman.png")
        st.write("**Relationship between each numeric feature and the category (eta squared)**")
        show_table("tables/eta_squared.csv")


# ---------------------------------------------------------------- page: about
def page_about():
    st.title("About")
    st.write("This app classifies cybersecurity attack scenarios into one of 28 security categories with a "
             "Random Forest model trained on the text of each scenario.")
    st.subheader("How it works")
    st.markdown(
        "1. **Clean** the text (fix glued list items, empty values).\n"
        "2. **Combine** the 11 text fields and build 8 length and count features.\n"
        "3. **TF-IDF** turns the text into numbers and **chi-square** keeps the 3,000 most useful terms.\n"
        f"4. A **Random Forest** ({load_meta().get('trees', 100)} trees) votes for the most likely category."
    )
    st.subheader("Dataset")
    st.markdown("[Cybersecurity Attack Dataset on Hugging Face](https://huggingface.co/datasets/ansulev/Cybersecurity_Attack_Dataset)")
    st.subheader("Team")
    st.write("Jean Carlo D. Floreta and Aaron Achilles R. Lindo (CST9/L)")


# ---------------------------------------------------------------- navigation
PAGES = {"Classify": page_classify, "Batch prediction": page_batch, "Model performance": page_performance,
         "Data explorer": page_data, "About": page_about}

st.sidebar.title("🛡️ Attack Scenario Classifier")
choice = st.sidebar.radio("Menu", list(PAGES), label_visibility="collapsed")
st.sidebar.caption("Random Forest · 28 categories")
PAGES[choice]()
