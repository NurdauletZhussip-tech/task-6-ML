# Task 6 report

Student ID: 24072729
Variant: 1

## Part A — Who will leave?

1. Used age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d, city, plan and contract. Left out customer_id (identifier), days_since_last_login (future leakage) and churned (label).
2. Precision@10% was 0.5617 (standard deviation 0.0294) across 25 validation folds from repeated stratified 5-fold CV. The estimate excludes future data and preprocessing is fit within each pipeline fold.
3. The model learns from a June training snapshot and may not generalize as well to the September test snapshot if customer behavior changes over time.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why:
2. How I chose the number of groups, and one line per group:
3. How I decided which records are suspicious:

## Part C — Support messages

1. My estimate of macro-F1, and how I got it:
2. The words my model relies on most for each topic, and what that told me:
