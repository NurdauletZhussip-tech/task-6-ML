# Task 6 report

Student ID: 24072729
Variant: 1

## Part A — Who will leave?

1. Used age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d, city, plan and contract. Left out customer_id (identifier), days_since_last_login (future leakage) and churned (label).
2. Precision@10% was 0.5617 (standard deviation 0.0294) across 25 validation folds from repeated stratified 5-fold CV. The estimate excludes future data and preprocessing is fit within each pipeline fold.
3. The model learns from a June training snapshot and may not generalize as well to the September test snapshot if customer behavior changes over time.

## Part B — Customer types, and records to check

1. Used monthly_spend_tg, data_gb, voice_min, roaming_days and topups_per_month; excluded customer_id and account_number as identifiers.
2. Used log1p for right-skewed roaming_days (skew 1.621); left the other features untransformed, then standardized all features so units do not dominate distance.
3. Compared silhouette, GMM BIC and ARI stability over five fixed seeds; chose stable KMeans k=4 (silhouette 0.5053, mean ARI 1.0000). GMM k=5 had lower stable-candidate BIC but created a broad small group of 46 (2.3%), so I did not treat it as a customer type without verification.
4. Segment 0, n=669: median spend 8495, data 40.0 GB and voice 153 min; data-heavy, higher-spend customers with little voice use.
5. Segment 1, n=588: median spend 8200, data 7.95 GB and voice 904 min; voice-heavy customers with low data use.
6. Segment 2, n=404: median spend 8435.5, data 19.8 GB and roaming 9 days; frequent roamers with elevated top-ups.
7. Segment 3, n=339: median spend 2979, data 4.0 GB and voice 125 min; low-spend customers with low data and voice use.
8. No impossible values were found; I selected the 40 largest within-segment robust monthly-spend residuals because the score drops from 9.061 at rank 40 to 3.998 at rank 41. This spend-versus-usage mismatch overlaps with 33 of the top 40 robust Mahalanobis candidates and has mean IsolationForest percentile 0.922, so the ranking targets inconsistent records rather than merely unusual customer profiles.

## Part C — Support messages

1. Word TF-IDF (1–2 grams) with LinearSVC reached macro-F1 0.8345 ± 0.0104 in StratifiedGroupKFold; identical cleaned bodies stayed in one fold.
2. Desk codes almost identify train topics (K4: 484/488 billing; M2: 322/326 account; R7: 452/456 network; T9: 324/330 device); test counts were K4 290, M2 288, R7 305, T9 317. Removed the full Ref/desk tail from train and test before vectorizing; verified no codes in vocabulary.
3. Found 8 repeated cleaned bodies with conflicting labels and common service phrases across topics; flagged conflicts for review rather than guessing which label is wrong.
4. Top cues include payment/price for billing, outage/website for network, modem/router for device, and app/profile/account for account. This suggests the model uses topic-related language, while generic service wording and inconsistent duplicate labels remain limitations.
