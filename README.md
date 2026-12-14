# Shopper Spectrum: Customer Segmentation and Product Recommendations

Machine-learning project on 12 months of online-retail transactions. It segments customers with **RFM analysis and K-Means** and recommends similar products with **item-based collaborative filtering**. Both are available in a Streamlit web app.

Live app: https://shopper-spectrum-customer-segmentation-qstjfyzkehmqpudrb9ojsh.streamlit.app/
Video walkthrough:https://drive.google.com/file/d/1gSGn6pNv1ow9KM-2JVy_wgqi6pbLHgFa/view?usp=drive_link
Author:Vullenga manik

## Why this matters

An online shop treats very different customers in the same way. Segmenting customers lets the business reward its best buyers, win back customers who are drifting away, and grow new ones. Product recommendations help customers find items they are likely to like and increase sales.

## Data

- 541,909 transaction lines, 1 Dec 2022 to 9 Dec 2023 (columns: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country).
- About 90% of the invoices come from the United Kingdom, so the results mainly describe UK customers.

## What was done

1. **Cleaning:** removed rows without CustomerID (135,080), cancelled invoices (8,905), non-positive quantities or prices (40) and exact duplicates (5,192). Then removed lines that are not real sales: postage, manual entries, fees and discounts (1,542), and orders that were cancelled within 60 minutes of being placed (465). Two of these were huge fake orders (80,995 and 74,215 units) that would otherwise have looked like the best-selling products.
   **Result: 390,685 lines, 4,333 customers, 3,658 products.**
2. **EDA:** transactions by country, top products, monthly trends, weekday and hour patterns, and the distribution of invoice and customer spending.
3. **RFM features** per customer: Recency (days since the last purchase), Frequency (number of invoices) and Monetary (total spend). The data is very skewed, so values were log-transformed and standardised.
4. **Clustering:** K-Means with k = 4, chosen with the elbow method and silhouette score (silhouette 0.336, Davies-Bouldin 1.014).
5. **Recommender:** a customer x product matrix (3,148 products bought by at least 5 customers, about 2% filled) and cosine similarity between products.
6. **App:** Streamlit, with a product recommendation tab and a customer segment predictor.

## Customer segments

| Segment | Customers | Recency (days) | Frequency (invoices) | Monetary | % of customers | % of revenue |
|---|---|---|---|---|---|---|
| High-Value | 715 | 12 | 13.6 | 7,648 | 16.5% | **64.7%** |
| Regular | 1,170 | 69 | 4.1 | 1,706 | 27.0% | 23.6% |
| Occasional | 876 | 21 | 2.0 | 511 | 20.2% | 5.3% |
| At-Risk | 1,572 | 188 | 1.3 | 344 | 36.3% | 6.4% |

- **High-Value:** about 16% of customers bring about 65% of revenue. Protect them with loyalty rewards and priority service.
- **Regular:** a steady middle group. Grow them with bundles and reminders.
- **Occasional:** bought recently but rarely and for small amounts. Many are probably new customers, so a welcome offer or a follow-up can help.
- **At-Risk:** the biggest group, but they have not bought for about six months. Try win-back campaigns, without overspending.

The segments overlap somewhat (silhouette about 0.34), so they should be read as practical groups, not sharp borders.

## Product recommender: evaluation

For 1,000 customers, one purchased product was hidden and the recommender had to bring it back in its top 10:

| Method | Hit rate @ 10 |
|---|---|
| Item-based collaborative filtering | **15.7%** |
| "Most popular products" baseline | 4.0% |

The recommender finds the hidden product almost four times as often as the popularity baseline. Example: customers who bought *JUMBO BAG RED RETROSPOT* also buy other jumbo bags (Pink Polkadot, Strawberry, Suki).

## Run the app

    pip install -r requirements.txt
    streamlit run app.py

- **Product recommendations tab:** choose a product and click *Get Recommendations* to see 5 similar products.
- **Customer segmentation tab:** enter Recency, Frequency and Monetary values and click *Predict Cluster*.

## Repository contents

- `Shopper_Spectrum.ipynb`: full analysis (cleaning, EDA, RFM, clustering, recommender, saving the models)
- `app.py`: Streamlit app
- `segmentation_model.json`: scaler values, cluster centres and segment names
- `product_neighbors.json`: the 10 most similar products for every product
- `requirements.txt`: dependencies
- `README.md`: this file

## Limitations and future work

- Mostly UK customers, and only about 12 months of data.
- Customer segments overlap, and K-Means assumes round clusters in log-RFM space.
- The recommender cannot recommend new products or serve new customers (the cold-start problem), and it ignores prices and product descriptions.
- Next steps: test other clustering methods (DBSCAN, Gaussian Mixtures), add a time-based evaluation for the recommender, and use product text features.
