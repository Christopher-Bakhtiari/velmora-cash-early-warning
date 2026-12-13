# Velmora Cash Early Warning

**Predicting late-paying invoices before they fall due: Power BI + Machine Learning on Microsoft Fabric.**

> Reporting tells you DSO went up last quarter. This tells you which invoices will be late next month.

![Status](https://img.shields.io/badge/Status-In_progress-F97316?style=flat-square)
![Microsoft Fabric](https://img.shields.io/badge/Microsoft_Fabric-117865?style=flat-square)
![Power BI](https://img.shields.io/badge/Power_BI-F2C811?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=flat-square)

*Built in public. Follow along on [LinkedIn](https://www.linkedin.com/in/chris-bakhtiari-businessintelligence).*

---

## The business problem

Velmora Components GmbH (fictional) grows revenue about 10% a year, yet in 2026 cash is tight. DSO rose from about 45 to about 60 days. Finance blames customers, sales blames operations, and nobody sees the next problem coming.

This project answers four CFO questions:

1. How much cash is tied up in receivables, and is it getting worse?
2. Why: which segments, customers and operational causes?
3. Which open invoices will be paid late in the next 30 and 60 days, and how many € are at risk?
4. What should credit control do this week?

## The approach

```
ERP data ──► Fabric lakehouse ──► ML notebook ──► Data Activator alerts ──► Credit control acts
                   │                    │                                          │
                   ▼                    ▼                                          │
           Power BI: why        Power BI: early warning                            │
                   ▲                                                               │
                   └──────────────── payments land in next week's data ◄───────────┘
```

- **Looking back (BI):** cash overview, DSO bridge, root causes from late deliveries to disputes to late payment
- **Looking ahead (ML):** weekly probability that each open invoice will be paid late, with the top 3 reasons per invoice
- **Acting (alerts):** CFO, credit controller and account manager are notified before the invoice is overdue

## Key findings

*To be added once the analysis is complete.*

## Screenshots

*To be added.*

## Repository structure

```
/docs         Business case, KPI dictionary, ML design, data model
/generator    Python script that creates the synthetic ERP data
/etl          Fabric notebooks: bronze → silver → gold
/ml           Feature engineering, training, scoring
/powerbi      Power BI project (PBIP / TMDL)
/screenshots  Dashboard images and demo video
```

## KPI definitions

See [`docs/`](docs/) for the full KPI dictionary: DSO, overdue share, aging, days late, dispute rate, collection effectiveness, OTIF, cash conversion cycle and € at risk.

## Tech stack

Microsoft Fabric (lakehouse, notebooks, Data Activator) · Power BI · Python · scikit-learn · LightGBM · SHAP · MLflow

## About the data

All data is **synthetic**, generated to mirror a German mid-size manufacturer, with realistic patterns deliberately built in. No real company, employer or client data is used.

## Author

**Christopher Bakhtiari**: engineer by training, BI Engineer connecting logistics, production and finance data.
[GitHub](https://github.com/Christopher-Bakhtiari) · [LinkedIn](https://www.linkedin.com/in/chris-bakhtiari-businessintelligence)
