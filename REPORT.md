# Task 6 report

Student ID: 24072729
Variant: 1

## Part A — Who will leave?

1. Used age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d, city, plan and contract.
2. Left out customer_id because it is an identifier, days_since_last_login because it contains future information, and churned because it is the target label.
3. Precision@10% was 0.5617 (SD 0.0294) over 25 repeated stratified validation folds. It is credible because leakage was excluded and preprocessing was fitted inside each fold.
4. One limit: the June training snapshot may not represent customer behavior in the September test snapshot.

## Part B — Customer types, and records to check

1. Used the five usage columns; excluded customer_id and account_number as identifiers. Applied log1p to roaming_days (skew 1.621), then standardized all features so units do not dominate distance.
2. Compared silhouette, GMM BIC and ARI stability; chose KMeans k=4 (silhouette 0.5053, ARI 1.0000). GMM k=5 had lower BIC (11758.8) but made a broad group of 46 (2.3%), so I did not use it as a segment.
3. Group 0 (669): data-heavy, higher spend; medians 8495 spend, 40.0 GB, 153 voice minutes.
4. Group 1 (588): voice-heavy; medians 8200 spend, 7.95 GB, 904 voice minutes.
5. Group 2 (404): frequent roamers; medians 8435.5 spend, 19.8 GB, 9 roaming days.
6. Group 3 (339): low usage and spend; medians 2979 spend, 4.0 GB, 125 voice minutes.
7. No impossible values were found; selected the 40 largest within-group robust spend residuals, with a sharp drop from 9.061 at rank 40 to 3.998 at rank 41. They overlap with 33 of the top 40 Mahalanobis records and average IsolationForest percentile 0.922, indicating cross-column mismatch.

## Part C — Support messages

1. Word TF-IDF with LinearSVC reached macro-F1 0.8345 (SD 0.0104) in 5-fold StratifiedGroupKFold; identical cleaned texts stayed together.
2. The Ref desk code nearly gives the train label: K4 484/488 billing, M2 322/326 account, R7 452/456 network, T9 324/330 device. Test counts: K4 290, M2 288, R7 305, T9 317; removed the full Ref tail before vectorizing and checked the vocabulary.
3. Billing cues: payment, month, price, refund, not. Network cues: outage, district, website, reach, keeps.
4. Device cues: modem, router, restarts, hotspot, tablet. Account cues: app, number, profile, want, log; these topic words show the model learned message content, not desk codes.
