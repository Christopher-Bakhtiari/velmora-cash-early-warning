# Data generator

Creates three years (Jan 2024 to Dec 2026) of synthetic ERP data for **Velmora Components GmbH**, a fictional German manufacturer of valves, fittings and seals.

## Run it

```bash
pip install -r requirements.txt
python generate_velmora_data.py          # writes 12 CSV files to ./output
python check_story.py                    # prints the business story the data tells
```

Same seed, same data: `python generate_velmora_data.py --seed 42` (default).

## What's in the data

| Table | Rows | Grain |
|---|---|---|
| dim_date | 1,277 | Day |
| dim_customer | 151 | Customer (OEM, distributor, aftermarket) |
| dim_product | 200 | SKU (valves, fittings, seals) |
| dim_production_line | 3 | Production line |
| fact_sales_order_line | ~43,000 | Order line |
| fact_delivery | ~43,000 | Delivery of an order line |
| fact_invoice | ~18,500 | Invoice (one per order) |
| fact_payment | ~17,600 | Payment (open invoices have none) |
| fact_dispute | ~1,900 | Invoice dispute |
| fact_inventory_monthly | 36 | Month-end inventory |
| fact_payables_monthly | 36 | Month-end payables |
| fact_gl_revenue_monthly | 36 | Revenue as booked in the GL (for reconciliation) |

## The story built into the data

| Year | What happens | What the KPIs show |
|---|---|---|
| 2024 | Healthy baseline | DSO about 44 days, OTIF about 97% |
| 2025 | Line 2 (fittings) degrades from April; a large new OEM joins in March on 90-day terms; 10 distributors start paying later from July | OTIF falls to about 83%; disputes rise |
| 2026 | Revenue still grows, but cash is tight | DSO about 60 days, OTIF about 80%, overdue share above 20% |

**Early-warning signal for the ML model:** the stressed distributors pay about 3 days later each month, so a rising days-late trend appears months before they become badly late.

All names and figures are fictional.
