import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from pathlib import Path

st.set_page_config(page_title="SmartCart | Market Basket Analytics", page_icon="🛒", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: #f6f8fb; padding: 16px; border-radius: 12px; border: 1px solid #e7ebf2;}
.hero {padding: 24px; border-radius: 16px; background: linear-gradient(120deg,#102a43,#256d85); color: white; margin-bottom: 18px;}
.hero h1 {color:white; margin:0; font-size:2.2rem;}
.hero p {color:#e6f3f7; margin:8px 0 0 0;}
.small-note {color:#64748b; font-size:0.9rem;}
</style>
<div class="hero">
<h1>🛒 SmartCart</h1>
<p>Market Basket Analysis · Discover what customers buy together</p>
</div>
""", unsafe_allow_html=True)

DATA_PATH = Path(__file__).parent / "data" / "groceries_sample.csv"

@st.cache_data
def load_sample():
    return pd.read_csv(DATA_PATH)

def normalize_transactions(df):
    required = {"TransactionID", "Item"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain these columns: TransactionID and Item.")
    clean = df[["TransactionID", "Item"]].dropna().copy()
    clean["TransactionID"] = clean["TransactionID"].astype(str).str.strip()
    clean["Item"] = clean["Item"].astype(str).str.strip().str.lower()
    clean = clean[(clean["TransactionID"] != "") & (clean["Item"] != "")]
    clean = clean.drop_duplicates()
    return clean

def build_basket(clean):
    return clean.groupby("TransactionID")["Item"].apply(list).tolist()

def moneyless_rule_table(rules):
    if rules.empty:
        return rules
    out = rules.copy()
    out["Antecedents"] = out["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    out["Consequents"] = out["consequents"].apply(lambda x: ", ".join(sorted(x)))
    cols = ["Antecedents", "Consequents", "support", "confidence", "lift"]
    return out[cols].sort_values(["lift", "confidence"], ascending=False)

with st.sidebar:
    st.header("⚙️ Analysis settings")
    source = st.radio("Choose data source", ["Built-in sample dataset", "Upload your CSV"])
    uploaded = None
    if source == "Upload your CSV":
        uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    min_support = st.slider("Minimum support", 0.01, 0.50, 0.03, 0.01,
                            help="Minimum fraction of transactions containing an itemset.")
    min_confidence = st.slider("Minimum confidence", 0.10, 1.00, 0.30, 0.05)
    min_lift = st.slider("Minimum lift", 0.50, 5.00, 1.00, 0.10)
    max_len = st.slider("Maximum items in a combination", 2, 5, 3)
    st.caption("Tip: Start with support 0.02–0.05 for the sample data.")

try:
    if source == "Built-in sample dataset":
        raw = load_sample()
    elif uploaded is not None:
        raw = pd.read_csv(uploaded)
    else:
        st.info("Upload a CSV file in the sidebar, or choose the built-in sample dataset.")
        st.stop()

    clean = normalize_transactions(raw)
    transactions = build_basket(clean)
    if len(transactions) < 2:
        st.error("At least two valid transactions are required.")
        st.stop()

    te = TransactionEncoder()
    encoded = te.fit(transactions).transform(transactions)
    basket_df = pd.DataFrame(encoded, columns=te.columns_)

    frequent = apriori(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
    if frequent.empty:
        st.warning("No frequent itemsets found. Try lowering minimum support.")
        st.stop()

    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    if not rules.empty:
        rules = rules[rules["lift"] >= min_lift].copy()

    total_transactions = len(transactions)
    unique_items = clean["Item"].nunique()
    total_records = len(clean)
    avg_basket = total_records / total_transactions

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{total_transactions:,}")
    c2.metric("Unique products", f"{unique_items:,}")
    c3.metric("Item records", f"{total_records:,}")
    c4.metric("Avg. basket size", f"{avg_basket:.2f}")

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔗 Association rules", "💡 Product finder", "🧾 Data preview"])

    with tab1:
        left, right = st.columns(2)
        with left:
            st.subheader("Most purchased products")
            counts = clean["Item"].value_counts().head(10).sort_values()
            fig, ax = plt.subplots(figsize=(7, 4))
            counts.plot(kind="barh", ax=ax)
            ax.set_xlabel("Number of transactions")
            ax.set_ylabel("")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.subheader("Frequent itemsets")
            display_frequent = frequent.copy()
            display_frequent["Items"] = display_frequent["itemsets"].apply(lambda x: ", ".join(sorted(x)))
            display_frequent = display_frequent[["Items", "support"]].sort_values("support", ascending=False).head(12)
            st.dataframe(display_frequent.style.format({"support": "{:.1%}"}), use_container_width=True, hide_index=True)
        st.markdown("**How to read this:** Support tells you what fraction of all transactions contain the item or combination.")

    with tab2:
        st.subheader("Rules discovered from customer baskets")
        if rules.empty:
            st.warning("No rules match these settings. Lower confidence/lift or support.")
        else:
            shown = moneyless_rule_table(rules)
            st.dataframe(shown.style.format({"support": "{:.1%}", "confidence": "{:.1%}", "lift": "{:.2f}"}),
                         use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download rules as CSV", shown.to_csv(index=False).encode("utf-8"),
                               "smartcart_association_rules.csv", "text/csv")
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.scatter(rules["support"], rules["confidence"], s=np.clip(rules["lift"]*35, 20, 300), alpha=0.65)
            ax.set_xlabel("Support")
            ax.set_ylabel("Confidence")
            ax.set_title("Rules: support vs confidence (bubble size reflects lift)")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        st.caption("A rule A → B means transactions containing A also tend to contain B. It does not prove that A causes B.")

    with tab3:
        st.subheader("Find products associated with an item")
        all_items = sorted(clean["Item"].unique())
        selected = st.selectbox("Choose a product", all_items)
        if not rules.empty:
            matches = rules[rules["antecedents"].apply(lambda x: selected in x)].copy()
            if matches.empty:
                st.info("No recommendations for this product under the current settings. Try lowering the thresholds.")
            else:
                matches["Recommendation"] = matches["consequents"].apply(lambda x: ", ".join(sorted(x)))
                matches = matches.sort_values(["lift", "confidence"], ascending=False)
                for _, row in matches.head(5).iterrows():
                    st.markdown(
                        f"""<div style="padding:14px 16px;border:1px solid #e2e8f0;border-radius:12px;margin:8px 0;background:#fbfdff">
                        <b>🛍️ {selected.title()} → {row['Recommendation'].title()}</b><br>
                        <span style="color:#475569">Confidence: {row['confidence']:.1%} &nbsp; | &nbsp; Lift: {row['lift']:.2f} &nbsp; | &nbsp; Support: {row['support']:.1%}</span></div>""",
                        unsafe_allow_html=True)
        else:
            st.info("No rules available. Adjust the analysis settings.")

    with tab4:
        st.subheader("Cleaned transaction data")
        st.dataframe(clean.head(100), use_container_width=True, hide_index=True)
        st.caption(f"Showing first 100 rows of {len(clean):,} cleaned item records.")
        st.download_button("⬇️ Download cleaned data", clean.to_csv(index=False).encode("utf-8"),
                           "smartcart_cleaned_transactions.csv", "text/csv")

except Exception as e:
    st.error(f"Could not analyse this file: {e}")
    st.markdown("Check that your CSV has two columns named **TransactionID** and **Item**, with one product per row.")
