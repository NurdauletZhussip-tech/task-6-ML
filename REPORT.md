# Task 6 report

Student ID: 24072729
Variant: 1

## Part A — Who will leave?

1. Columns used, and every column left out with its reason: used age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d, city, plan, contract. Left out customer_id (identifier), churned (the target) and days_since_last_login (counted to the export date: mean 56.3 days for churned vs 3.7 for others in train, so it holds future information).
2. My estimate of precision at 10 %, and how I got it: 0.562 (SD 0.029), Random Forest, precision in the top 10 % of each validation fold, stratified 5-fold repeated 5 times, preprocessing fitted inside each fold. It uses no leaked column; it may be slightly optimistic because the model was chosen on the same folds.
3. One limit of my model: it learned from the June snapshot only and is applied to September, so seasonal or market changes are not tested.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why: dropped customer_id and account_number (identifiers); log1p on the strongly right-skewed roaming_days; standardised all five usage columns so that units do not dominate distances.
2. How I chose the number of groups, and one line per group: compared KMeans and GaussianMixture for k=2..8; KMeans k=4 had the best silhouette (0.505) and was stable across seeds (ARI 1.00). GMM BIC preferred more groups, but the extra small group at k=5 (46 customers) was mixed.Compared stable GMM solutions, BIC preferred k=5, but it introduced a small heterogeneous component of 46 customers. Therefore, I selected KMeans k=4 based on its higher silhouette score (0.5053) and perfect stability across random seeds (ARI 1.00).
   - Group 0 (669): data-heavy (median 40 GB, 153 voice min).
   - Group 1 (588): voice-heavy (median 904 min, 8 GB).
   - Group 2 (404): frequent roamers (median 9 roaming days).
   - Group 3 (339): low use and low spend (median 2979 tg).
3. How I decided which records are suspicious: within each group, a robust (Huber) regression predicted spend from the other columns; I took the 40 largest scaled residuals (rank 40: 9.06, rank 41: 4.00). Robust Mahalanobis distance agreed on 33 of 40, IsolationForest on only 8.

## Part C — Support messages

1. My estimate of macro-F1, and how I got it: 0.835 (SD 0.010), word 1-2 gram TF-IDF + LinearSVC, StratifiedGroupKFold(5) with identical ticket texts kept in one fold, after removing the "Ref ..., desk ..." line.
2. The words my model relies on most for each topic, and what that told me: billing: payment, month, price, refund; network: outage, district, website, reach; device: modem, router, restarts, hotspot; account: app, number, profile, log. These are topic words. The removed desk code matched the topic in over 97 % of train tickets but new tickets are unread, so it cannot be trusted there. Some boilerplate word pairs also get high weights, and 8 repeated texts have conflicting labels, so vague tickets stay unreliable.
