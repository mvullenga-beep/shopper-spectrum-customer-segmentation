import json
import numpy as np
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")


@st.cache_data
def load_assets():
    """Load the saved models once (not on every click)."""
    with open("segmentation_model.json") as f:
        seg = json.load(f)
    with open("product_neighbors.json") as f:
        neighbors = json.load(f)
    return seg, neighbors


seg, neighbors = load_assets()

SEGMENT_INFO = {
    "High-Value": ("🌟", "Frequent, recent and big spenders. Reward them: loyalty points, early access, priority service."),
    "Regular": ("🙂", "Steady customers with a decent number of orders. Grow them with bundles and reminders."),
    "Occasional": ("🛍️", "Bought recently but rarely and for small amounts. Often new customers: send a welcome offer or a follow-up."),
    "At-Risk": ("⚠️", "Have not bought for a long time and bought only a few times. Try a win-back campaign (a discount or a 'we miss you' email)."),
}


def predict_segment(recency, frequency, monetary):
    """Same steps as in training: log -> standardise -> nearest cluster centre."""
    x = np.log1p(np.array([recency, frequency, monetary], dtype=float))
    z = (x - np.array(seg["scaler_mean"])) / np.array(seg["scaler_scale"])
    distances = np.linalg.norm(np.array(seg["centers"]) - z, axis=1)
    return seg["cluster_to_segment"][str(int(np.argmin(distances)))]


st.title("🛒 Shopper Spectrum")
st.caption("Customer segmentation and product recommendations for an online retailer")

tab1, tab2 = st.tabs(["🎁 Product recommendations", "👥 Customer segmentation"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.subheader("Find similar products")
    st.write("Pick a product (you can type to search). The app shows 5 products that customers who bought it also tend to buy.")
    product = st.selectbox("Product name", sorted(neighbors.keys()), index=None, placeholder="Type or choose a product...")
    if st.button("Get Recommendations"):
        if not product:
            st.warning("Please choose a product first.")
        else:
            st.success(f"Customers who bought **{product}** also bought:")
            for i, (name, score) in enumerate(neighbors[product][:5], start=1):
                st.write(f"**{i}. {name}**  \nSimilarity: {score:.2f}")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.subheader("Predict the customer segment")
    st.write("Enter the customer's RFM values (Recency, Frequency, Monetary).")
    recency = st.number_input("Recency: days since the last purchase", min_value=0, max_value=1000, value=30, step=1)
    frequency = st.number_input("Frequency: number of purchases (invoices)", min_value=1, max_value=1000, value=5, step=1)
    monetary = st.number_input("Monetary: total amount spent", min_value=0.0, max_value=1_000_000.0, value=500.0, step=50.0)
    if st.button("Predict Cluster"):
        segment = predict_segment(recency, frequency, monetary)
        icon, advice = SEGMENT_INFO.get(segment, ("", ""))
        st.success(f"{icon} This customer belongs to the **{segment}** segment.")
        st.write(advice)
        p = seg["profiles"].get(segment)
        if p:
            st.caption(f"Typical {segment} customer: last purchase {p['recency']:.0f} days ago, "
                       f"{p['frequency']:.1f} purchases, {p['monetary']:,.0f} spent. "
                       f"This segment is {p['share_customers']:.1f}% of customers and brings {p['share_revenue']:.1f}% of revenue.")
