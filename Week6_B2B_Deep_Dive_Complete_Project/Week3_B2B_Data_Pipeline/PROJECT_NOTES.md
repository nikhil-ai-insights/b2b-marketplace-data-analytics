# Project notes

## Week 3
- Implemented repeatable extraction, validation, transformation and reporting across the customer-profile, product-catalogue and B2B-order CSVs.
- Calculated baseline business metrics, quality checks, monthly/category order metrics and SQLite analytical views.
- Maintained the source files and a hash-based run manifest.

## Week 6
- Added buyer-level RFM segmentation across the 187 B2B buyers.
- Added maturity-aware quarterly cohort repeat-activity analysis.
- Added category, payment-term, monthly and annual performance analysis.
- Added product-level gross-margin and stock-cover segmentation.
- Added eight exploratory statistical tests with effect sizes and Benjamini-Hochberg adjusted q-values.
- Created executed Jupyter Notebook, DOCX/PDF report, CSV output tables, visualisations, SQLite database, SQL views and five automated tests.
- Maintained explicit data limitations: no customer-to-buyer crosswalk, no order product key, no lead-level predictors/conversion target, and sparse customer churn labels.

Run Week 6 with `python src/deep_dive.py`; run all checks with `python -m unittest discover -s tests -v`.
