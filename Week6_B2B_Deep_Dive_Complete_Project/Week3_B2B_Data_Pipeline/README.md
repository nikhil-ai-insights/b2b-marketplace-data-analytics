# B2B Marketplace Analytics — Week 3 Pipeline + Week 6 Deep Dive

## Project overview
This repository contains the Week 3 repeatable ETL/baseline pipeline and the Week 6 analytical deep dive built from the three supplied files: customer profiles, product catalogue and B2B orders.

Week 6 covers:
- Buyer-level RFM segmentation across 187 B2B buyers.
- Quarterly buyer cohort activity/retention with maturity-aware denominators.
- Category, payment-term, monthly and year-over-year order performance.
- Product-level gross-margin and inventory-cover segmentation.
- Eight exploratory statistical tests with effect sizes and Benjamini-Hochberg false-discovery-rate adjustment.
- Data-quality diagnostics, an SQLite analytics database, charts and a Jupyter Notebook.

## Important scope and data limitations
The customer profiles and B2B orders cannot be joined: `Customer_ID` values do not match `buyer_id` values. The B2B order file has no product identifier, so product-level catalogue metrics are analysed separately from B2B order performance. These limitations are documented rather than hidden.

The customer profile extract has 6 positive churn labels out of 200 (3%), 42 purchase-date chronology anomalies, and 2 of the 6 churn-positive records also have a date anomaly. This is not a reliable target for predictive modelling without data remediation and more positive examples.

The supplied files do not include lead-level industry, company size, enquiry type, response time, RFQ count, or verified lead-conversion labels. Therefore, no lead-scoring model, AUC, false-positive rate or 5,000-new-lead CRM export is claimed.

## Folder structure

```text
Week3_B2B_Data_Pipeline/
├── data/raw/                      # Original supplied CSVs
├── data/processed/                 # Week 3 processed CSVs
├── notebooks/
│   ├── week3_pipeline_baseline.ipynb
│   └── week6_deep_dive_analysis.ipynb
├── src/
│   ├── pipeline.py                 # Week 3 ETL pipeline
│   └── deep_dive.py                # Week 6 deep-dive analysis
├── sql/
│   ├── views.sql
│   └── week6_deep_dive_views.sql
├── outputs/
│   ├── ...                         # Week 3 baseline outputs
│   └── week6_deep_dive/            # Week 6 CSVs, charts, DB, manifest
├── reports/
│   ├── Week6_Deep_Dive_Analysis.docx
│   └── Week6_Deep_Dive_Analysis.pdf
├── tests/
│   ├── test_pipeline.py
│   └── test_week6_deep_dive.py
└── requirements.txt
```

## Run Week 6 analysis
Use Python 3.10+ from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/deep_dive.py
python -m unittest discover -s tests -v
```

The script reads `data/raw/`, regenerates `outputs/week6_deep_dive/`, creates the SQLite database and charts, and writes a source-file SHA-256 manifest.

## Key Week 6 findings (from supplied data)
- 600 B2B orders, 187 unique buyers and 80 sellers between 2023-01-02 and 2024-12-31.
- Total B2B GMV: approximately INR 396.88 crore; average order value: approximately INR 66.15 lakh.
- RFM segments: 34 Champions, 52 Loyal / High Value, 54 Potential, 24 At Risk and 23 Hibernating.
- Champions and Loyal / High Value contribute approximately 68.15% of B2B order value.
- 2024 GMV declined 10.53% versus 2023; order count declined 7.07%.
- On-time delivery rose from 74.92% in 2023 to 80.28% in 2024; the year association test is not significant at 5% (p approximately 0.141 before multiple-test adjustment).
- Pooled Q+1 repeat activity is 28.18% for cohorts with a full quarter of follow-up; this metric counts reactivation in the exact quarter.
- Product catalogue mean gross margin is 58.62%; aggregate stock cover is 2.63 months.
- Five products have <=1 month of stock cover and 14 have >4 months of cover.
- None of the eight exploratory statistical tests is significant after Benjamini-Hochberg adjustment at 5%.

## Interpretation notes
RFM thresholds use quintile ranks of recency, frequency and monetary value, with recency reversed. Cohort follow-up rates are calculated only for cohorts with the relevant follow-up period observable. The cohort metric is quarterly repeat activity, not a strict survival/churn estimate: a buyer can return after an inactive quarter. Product stock cover uses supplied average monthly sales and does not account for supplier lead times, safety stock, MOQ or seasonality. All comparisons are descriptive/exploratory; non-significant tests do not prove equality.

## Publishing to GitHub
Create a repository (or use the existing Week 3 repository), add this project folder, then push the committed branch. The GitHub URL should be pasted into the milestone form only after it is live. No public URL is claimed by this local artifact.
