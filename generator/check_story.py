"""
Sanity check: does the generated data tell the intended story?

Usage:
    python check_story.py               # reads ./output
    python check_story.py --data data
"""
import argparse
import os

import pandas as pd

LATE_GRACE_DAYS = 15


def load(folder, name, dates=()):
    return pd.read_csv(os.path.join(folder, f"{name}.csv"), parse_dates=list(dates))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="output")
    a = ap.parse_args()

    cust = load(a.data, "dim_customer")
    inv = load(a.data, "fact_invoice", ["invoice_date", "due_date"])
    pay = load(a.data, "fact_payment", ["payment_date"])
    dlv = load(a.data, "fact_delivery", ["ship_date"])
    dsp = load(a.data, "fact_dispute", ["opened_date"])
    cutoff = pd.Timestamp("2026-12-31")

    inv = inv.merge(pay[["invoice_id", "payment_date"]], on="invoice_id", how="left")
    inv = inv.merge(cust[["customer_id", "segment", "customer_name"]], on="customer_id")
    inv["year"] = inv.invoice_date.dt.year

    print("\n1) Revenue by year (EUR m) and segment share")
    rev = inv.pivot_table(index="year", columns="segment", values="amount_eur", aggfunc="sum") / 1e6
    rev["Total"] = rev.sum(axis=1)
    print(rev.round(1).to_string())

    print("\n2) DSO at quarter-end (open AR / revenue last 90 days x 90)")
    rows = []
    for q in pd.date_range("2024-03-31", "2026-12-31", freq="QE"):
        open_ar = inv[(inv.invoice_date <= q) & ((inv.payment_date.isna()) | (inv.payment_date > q))].amount_eur.sum()
        rev90 = inv[(inv.invoice_date > q - pd.Timedelta(days=90)) & (inv.invoice_date <= q)].amount_eur.sum()
        overdue = inv[(inv.due_date < q) & (inv.invoice_date <= q) &
                      ((inv.payment_date.isna()) | (inv.payment_date > q))].amount_eur.sum()
        rows.append({"quarter_end": q.date(), "open_AR_m": round(open_ar / 1e6, 2),
                     "DSO": round(open_ar / rev90 * 90, 1), "overdue_share_%": round(overdue / open_ar * 100, 1)})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n3) OTIF by quarter (on time AND complete)")
    dlv["q"] = dlv.ship_date.dt.to_period("Q")
    otif = dlv.groupby("q").apply(lambda d: (d.is_on_time & d.is_complete).mean() * 100, include_groups=False)
    print(otif.round(1).to_string())

    print("\n4) Late payment share (> 15 days after due) and dispute rate, by year")
    paid = inv[inv.payment_date.notna()].copy()
    paid["days_late"] = (paid.payment_date - paid.due_date).dt.days
    inv["is_late"] = ((inv.payment_date - inv.due_date).dt.days > LATE_GRACE_DAYS) | \
                     (inv.payment_date.isna() & ((cutoff - inv.due_date).dt.days > LATE_GRACE_DAYS))
    inv["disputed"] = inv.invoice_id.isin(dsp.invoice_id)
    print(inv.groupby("year")[["is_late", "disputed"]].mean().mul(100).round(1).to_string())

    print("\n5) Average days late by quarter of payment: stressed-looking distributors vs others")
    paid["q"] = paid.payment_date.dt.to_period("Q")
    dist = paid[paid.segment == "Distributor"]
    trend = dist.groupby(["customer_id"]).apply(
        lambda d: d[d.payment_date >= "2026-01-01"].days_late.mean() - d[d.payment_date < "2025-07-01"].days_late.mean(),
        include_groups=False)
    stressed = trend.sort_values(ascending=False).head(10).index
    dist = dist.assign(group=dist.customer_id.isin(stressed).map({True: "top-10 slipping", False: "other distributors"}))
    print(dist.pivot_table(index="q", columns="group", values="days_late", aggfunc="mean").round(1).to_string())

    print("\n6) Open invoices at cut-off:", int(inv.payment_date.isna().sum()),
          f"(EUR {inv[inv.payment_date.isna()].amount_eur.sum() / 1e6:.1f} m)")


if __name__ == "__main__":
    main()
