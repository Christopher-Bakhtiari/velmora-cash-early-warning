"""
Velmora Components GmbH - synthetic ERP data generator
=======================================================

Creates three years (2024-2026) of realistic order-to-cash data for a fictional
German mid-size manufacturer, with business problems deliberately built in:

  1. Line 2 (fittings) degrades from April 2025 -> late and short deliveries.
  2. Late or short deliveries trigger invoice disputes -> payment waits.
  3. A large new OEM customer (from March 2025) gets 90-day payment terms.
  4. About 10 distributors come under financial stress from July 2025 and
     pay a little later every month (the early-warning signal for the ML model).
  5. December invoices are paid later (seasonal effect).

Usage:
    python generate_velmora_data.py                 # writes CSVs to ./output
    python generate_velmora_data.py --out data --seed 7

All names and numbers are fictional.
"""

import argparse
import os
from datetime import date

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-12-31")          # data cut-off: invoices unpaid by then stay open
LINE2_DECLINE_START = pd.Timestamp("2025-04-01")
LINE2_DECLINE_FULL = pd.Timestamp("2025-12-01")
NEW_OEM_START = pd.Timestamp("2025-03-01")
STRESS_START = pd.Timestamp("2025-07-01")

SEGMENTS = {
    # segment: (count, orders/month mean, lines/order mean, qty/line mean, terms options)
    "OEM": (8, 6.5, 4.0, 100, [45, 60]),
    "Distributor": (50, 3.5, 3.0, 50, [30, 45]),
    "Aftermarket": (92, 2.5, 1.6, 30, [14, 30]),
}
FAMILIES = {
    # family: (production line, sku count, price range EUR)
    "Valves": ("L1", 70, (40, 260)),
    "Fittings": ("L2", 80, (8, 70)),
    "Seals": ("L3", 50, (2, 25)),
}
REGIONS = ["NRW", "Bavaria", "Baden-Wuerttemberg", "Lower Saxony", "Hesse",
           "Saxony", "Netherlands", "Austria", "Poland", "France"]
ACCOUNT_MANAGERS = ["Lena Hoffmann", "Jonas Weber", "Miriam Schulz",
                    "Tobias Krause", "Sara Yilmaz", "David Neumann"]

NAME_A = ["Alder", "Berg", "Cobalt", "Dorn", "Elster", "Falk", "Gran", "Hain",
          "Iser", "Jade", "Kessel", "Lahn", "Moor", "Nord", "Ostra", "Pilz",
          "Quell", "Rhen", "Sund", "Tann", "Ufer", "Velt", "Wend", "Zink"]
NAME_B = ["tech", "werk", "flow", "hydraulik", "anlagen", "industrie",
          "service", "parts", "systeme", "handel", "pumpen", "fluid"]
LEGAL = ["GmbH", "GmbH & Co. KG", "AG", "KG", "B.V.", "GmbH"]


def months_between(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (b.year - a.year) * 12 + (b.month - a.month) + (b.day - a.day) / 30.0


def line2_degradation(d: pd.Timestamp) -> float:
    """0 before April 2025, ramps to 1 by December 2025, stays at 1."""
    if d < LINE2_DECLINE_START:
        return 0.0
    if d >= LINE2_DECLINE_FULL:
        return 1.0
    return (d - LINE2_DECLINE_START).days / (LINE2_DECLINE_FULL - LINE2_DECLINE_START).days


# ----------------------------------------------------------------------------
# Dimensions
# ----------------------------------------------------------------------------
def build_dim_date() -> pd.DataFrame:
    d = pd.DataFrame({"date": pd.date_range(START, pd.Timestamp("2027-06-30"), freq="D")})
    d["year"] = d.date.dt.year
    d["quarter"] = d.date.dt.quarter
    d["month"] = d.date.dt.month
    d["month_name"] = d.date.dt.strftime("%b")
    d["year_month"] = d.date.dt.strftime("%Y-%m")
    d["iso_week"] = d.date.dt.isocalendar().week.astype(int)
    d["weekday"] = d.date.dt.dayofweek + 1
    d["is_month_end"] = d.date.dt.is_month_end
    d["is_quarter_end"] = d.date.dt.is_quarter_end
    return d


def build_dim_production_line() -> pd.DataFrame:
    return pd.DataFrame({
        "line_id": ["L1", "L2", "L3"],
        "line_name": ["Line 1 - Valves", "Line 2 - Fittings", "Line 3 - Seals"],
        "capacity_units_per_day": [1200, 4500, 9000],
        "commissioned_year": [2016, 2009, 2019],
    })


def build_dim_product(rng) -> pd.DataFrame:
    rows = []
    pid = 1
    for fam, (line, n, (lo, hi)) in FAMILIES.items():
        prices = np.round(rng.uniform(lo, hi, n), 2)
        for i in range(n):
            price = prices[i]
            rows.append({
                "product_id": f"P{pid:04d}",
                "product_name": f"{fam[:-1]} {rng.choice(['DN', 'G', 'R', 'S'])}{rng.integers(10, 99)}-{i + 1:02d}",
                "product_family": fam,
                "production_line": line,
                "unit_price_eur": price,
                "unit_cost_eur": round(price * rng.uniform(0.55, 0.72), 2),
            })
            pid += 1
    return pd.DataFrame(rows)


def build_dim_customer(rng) -> pd.DataFrame:
    rows = []
    used = set()
    cid = 1

    def name():
        while True:
            n = f"{rng.choice(NAME_A)}{rng.choice(NAME_B)} {rng.choice(LEGAL)}"
            if n not in used:
                used.add(n)
                return n

    for seg, (count, opm, lpo, qpl, terms) in SEGMENTS.items():
        for _ in range(count):
            size = float(rng.lognormal(0, 0.45))          # relative customer size
            if seg == "OEM":
                base_delay = rng.normal(1, 2)
            elif seg == "Distributor":
                base_delay = rng.normal(3, 3)
            else:
                base_delay = rng.normal(5, 5)
            rows.append({
                "customer_id": f"C{cid:04d}",
                "customer_name": name(),
                "segment": seg,
                "region": rng.choice(REGIONS, p=[.22, .16, .16, .1, .08, .06, .07, .06, .05, .04]),
                "account_manager": rng.choice(ACCOUNT_MANAGERS),
                "customer_since": pd.Timestamp(rng.integers(2008, 2024), rng.integers(1, 13), 1),
                "payment_terms_days": int(rng.choice(terms)),
                "sim_size": size,
                "sim_opm": opm * size,
                "sim_lpo": lpo,
                "sim_qpl": qpl,
                "sim_base_delay": float(np.clip(base_delay, -5, 18)),
                "sim_stressed": False,
                "sim_start": START,
            })
            cid += 1

    # the big new OEM: many small, frequent orders on 90-day terms
    rows.append({
        "customer_id": f"C{cid:04d}",
        "customer_name": "Nordhaven Antriebstechnik AG",
        "segment": "OEM",
        "region": "Lower Saxony",
        "account_manager": "Jonas Weber",
        "customer_since": NEW_OEM_START,
        "payment_terms_days": 90,
        "sim_size": 3.0,
        "sim_opm": 22.0,
        "sim_lpo": 2.0,
        "sim_qpl": 90,
        "sim_base_delay": 0.5,
        "sim_stressed": False,
        "sim_start": NEW_OEM_START,
    })

    df = pd.DataFrame(rows)

    # pick 10 mid-size distributors that will come under financial stress
    dist = df[df.segment == "Distributor"].sort_values("sim_size")
    stressed_ids = dist.iloc[15:45].sample(10, random_state=int(rng.integers(1e9))).customer_id
    df.loc[df.customer_id.isin(stressed_ids), "sim_stressed"] = True
    return df


# ----------------------------------------------------------------------------
# Facts
# ----------------------------------------------------------------------------
def build_orders_and_deliveries(rng, customers, products):
    prod_by_family = {f: list(products[products.product_family == f].itertuples()) for f in FAMILIES}
    family_mix = {
        "OEM": [0.45, 0.40, 0.15],
        "Distributor": [0.30, 0.45, 0.25],
        "Aftermarket": [0.20, 0.35, 0.45],
    }
    lead_days = {"OEM": (10, 21), "Distributor": (5, 12), "Aftermarket": (3, 8)}
    season = {1: 1.0, 2: 1.0, 3: 1.08, 4: 1.0, 5: 1.02, 6: 1.0,
              7: 0.95, 8: 0.78, 9: 1.05, 10: 1.08, 11: 1.05, 12: 0.85}

    new_oem_id = customers.customer_id.iloc[-1]
    order_lines, deliveries = [], []
    order_no, line_no, deliv_no = 1, 1, 1
    months = pd.date_range(START, END, freq="MS")

    for c in customers.itertuples():
        for m in months:
            if m < c.sim_start:
                continue
            years = (m - START).days / 365.25
            growth = 1.04 ** years
            n_orders = rng.poisson(c.sim_opm * season[m.month] * growth)
            days_in_month = m.days_in_month
            for _ in range(n_orders):
                odate = m + pd.Timedelta(days=int(rng.integers(0, days_in_month)))
                if odate > END:
                    continue
                lo, hi = lead_days[c.segment]
                promised = odate + pd.Timedelta(days=int(rng.integers(lo, hi + 1)))
                n_lines = max(1, rng.poisson(c.sim_lpo - 1) + 1)
                fams = rng.choice(list(FAMILIES), size=n_lines, p=family_mix[c.segment])
                price_index = 1.03 ** years
                for fam in fams:
                    skus = prod_by_family[fam]
                    p = skus[int(rng.integers(len(skus)))]
                    qty = max(1, int(rng.gamma(2.0, c.sim_qpl / 2.0)))
                    unit_price = round(p.unit_price_eur * price_index, 2)
                    net = round(qty * unit_price, 2)
                    order_lines.append({
                        "order_line_id": f"OL{line_no:07d}",
                        "order_id": f"SO{order_no:06d}",
                        "customer_id": c.customer_id,
                        "product_id": p.product_id,
                        "order_date": odate.date(),
                        "promised_date": promised.date(),
                        "qty": qty,
                        "unit_price_eur": unit_price,
                        "net_amount_eur": net,
                    })

                    # ---- delivery performance (Line 2 problem) ----
                    deg = line2_degradation(promised)
                    if p.production_line == "L2":
                        p_late, p_short = 0.02 + 0.30 * deg, 0.008 + 0.07 * deg
                    else:
                        p_late, p_short = 0.02 + 0.03 * deg, 0.008 + 0.005 * deg
                    if c.customer_id == new_oem_id:   # new OEM: tight schedules
                        p_late += 0.03
                    is_late = rng.random() < p_late
                    if is_late:
                        days_late = int(np.clip(rng.gamma(2.0, 2.5 + 3 * deg), 1, 30))
                        ship = promised + pd.Timedelta(days=days_late)
                    else:
                        days_late = 0
                        ship = promised - pd.Timedelta(days=int(rng.integers(0, 3)))
                    is_complete = rng.random() >= p_short
                    delivered = qty if is_complete else max(0, int(qty * rng.uniform(0.4, 0.9)))
                    is_express = bool(is_late and rng.random() < 0.55)
                    freight = round(net * 0.015 * (3.5 if is_express else 1.0) + 12, 2)
                    if ship > END:          # not yet shipped at cut-off: open order line, no delivery
                        line_no += 1
                        continue
                    deliveries.append({
                        "delivery_id": f"DL{deliv_no:07d}",
                        "order_line_id": f"OL{line_no:07d}",
                        "order_id": f"SO{order_no:06d}",
                        "ship_date": ship.date(),
                        "delivered_qty": delivered,
                        "days_late": days_late,
                        "is_on_time": not is_late,
                        "is_complete": is_complete,
                        "is_express": is_express,
                        "freight_cost_eur": freight,
                    })
                    line_no += 1
                    deliv_no += 1
                order_no += 1

    return pd.DataFrame(order_lines), pd.DataFrame(deliveries)


def build_invoices_disputes_payments(rng, customers, order_lines, deliveries):
    ol = order_lines.merge(deliveries, on=["order_line_id", "order_id"])
    ol["invoiced_amount"] = (ol.delivered_qty * ol.unit_price_eur).round(2)
    ol["ship_date"] = pd.to_datetime(ol.ship_date)

    inv = ol.groupby(["order_id", "customer_id"]).agg(
        invoice_date=("ship_date", "max"),
        amount_eur=("invoiced_amount", "sum"),
        any_late=("is_on_time", lambda s: (~s).any()),
        max_days_late=("days_late", "max"),
        any_short=("is_complete", lambda s: (~s).any()),
    ).reset_index()
    inv = inv[(inv.amount_eur > 0) & (inv.invoice_date <= END)].copy()
    inv = inv.sort_values("invoice_date").reset_index(drop=True)
    inv["invoice_id"] = [f"INV{i + 1:06d}" for i in range(len(inv))]

    cust = customers.set_index("customer_id")
    inv["payment_terms_days"] = inv.customer_id.map(cust.payment_terms_days)
    inv["due_date"] = inv.invoice_date + pd.to_timedelta(inv.payment_terms_days, unit="D")

    disputes, payments = [], []
    dno = pno = 1
    big_invoice = 4 * inv.amount_eur.median()
    cust_rows = {cid: row for cid, row in cust.iterrows()}
    for r in inv.itertuples():
        c = cust_rows[r.customer_id]
        # ---- disputes ----
        reason = None
        if r.any_late and rng.random() < 0.40:
            reason = "Late delivery"
        elif r.any_short and rng.random() < 0.50:
            reason = "Short delivery"
        elif rng.random() < 0.012:
            reason = "Price difference"
        resolved = None
        if reason:
            opened = r.invoice_date + pd.Timedelta(days=int(rng.integers(3, 16)))
            years = (opened - START).days / 365.25
            resolved = opened + pd.Timedelta(days=int(rng.gamma(2.0, (9 + 7 * years))))
            disputes.append({
                "dispute_id": f"DSP{dno:05d}",
                "invoice_id": r.invoice_id,
                "opened_date": opened.date(),
                "resolved_date": resolved.date() if resolved <= END else None,
                "reason": reason,
            })
            dno += 1

        # ---- payment behaviour ----
        delay = c.sim_base_delay + rng.normal(0, 4)
        if c.sim_stressed and r.due_date > STRESS_START:
            delay += min(45, 3.0 * months_between(STRESS_START, r.due_date))
        if r.invoice_date.month == 12:
            delay += 10
        if r.amount_eur > big_invoice:
            delay += 2
        pay_date = r.due_date + pd.Timedelta(days=int(round(delay)))
        pay_date = max(pay_date, r.invoice_date + pd.Timedelta(days=1))
        if resolved is not None:
            pay_date = max(pay_date, resolved + pd.Timedelta(days=int(rng.integers(3, 11))))
        if pay_date <= END:
            payments.append({
                "payment_id": f"PAY{pno:06d}",
                "invoice_id": r.invoice_id,
                "payment_date": pay_date.date(),
                "amount_eur": round(r.amount_eur, 2),
            })
            pno += 1

    fact_invoice = inv[["invoice_id", "order_id", "customer_id", "invoice_date", "due_date",
                        "amount_eur", "payment_terms_days"]].copy()
    fact_invoice["invoice_date"] = fact_invoice.invoice_date.dt.date
    fact_invoice["due_date"] = fact_invoice.due_date.dt.date
    fact_invoice["amount_eur"] = fact_invoice.amount_eur.round(2)
    return fact_invoice, pd.DataFrame(disputes), pd.DataFrame(payments)


def build_monthly_context(rng, order_lines, products, invoices):
    """Inventory, payables and GL revenue at month-end (context for the cash conversion cycle)."""
    ol = order_lines.merge(products[["product_id", "unit_cost_eur"]], on="product_id")
    ol["cogs"] = ol.qty * ol.unit_cost_eur
    ol["month"] = pd.to_datetime(ol.order_date).dt.to_period("M")
    cogs_m = ol.groupby("month").cogs.sum()

    inv = invoices.copy()
    inv["month"] = pd.to_datetime(inv.invoice_date).dt.to_period("M")
    rev_m = inv.groupby("month").amount_eur.sum()

    rows_i, rows_p, rows_g = [], [], []
    for m in pd.period_range(START, END, freq="M"):
        ts = m.to_timestamp()
        cogs = float(cogs_m.get(m, 0))
        # safety stock is built up after the stock-outs of 2025 -> DIO rises
        dio = 58 + 16 * line2_degradation(ts) + rng.normal(0, 2)
        dpo = 41 + rng.normal(0, 2)
        rows_i.append({"month_end": m.to_timestamp(how="end").date(), "cogs_eur": round(cogs, 2),
                       "inventory_balance_eur": round(cogs / 30 * dio, 2)})
        rows_p.append({"month_end": m.to_timestamp(how="end").date(), "purchases_eur": round(cogs * 0.62, 2),
                       "payables_balance_eur": round(cogs * 0.62 / 30 * dpo, 2)})
        rows_g.append({"month_end": m.to_timestamp(how="end").date(), "account": "4000 Revenue",
                       "gl_revenue_eur": round(float(rev_m.get(m, 0)), 2)})
    return pd.DataFrame(rows_i), pd.DataFrame(rows_p), pd.DataFrame(rows_g)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Generate Velmora synthetic ERP data")
    ap.add_argument("--out", default="output", help="output folder for CSV files")
    ap.add_argument("--seed", type=int, default=42, help="random seed (same seed = same data)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    print("Building dimensions ...")
    dim_date = build_dim_date()
    dim_line = build_dim_production_line()
    dim_product = build_dim_product(rng)
    customers = build_dim_customer(rng)

    print("Building orders and deliveries ...")
    order_lines, deliveries = build_orders_and_deliveries(rng, customers, dim_product)

    print("Building invoices, disputes and payments ...")
    invoices, disputes, payments = build_invoices_disputes_payments(rng, customers, order_lines, deliveries)

    inv_m, pay_m, gl_m = build_monthly_context(rng, order_lines, dim_product, invoices)

    # credit limit ~ 1.5x the customer's typical open balance
    annual = invoices.groupby("customer_id").amount_eur.sum() / 3
    customers["credit_limit_eur"] = (
        (annual * customers.set_index("customer_id").payment_terms_days / 365 * 1.5)
        .reindex(customers.customer_id).fillna(10000).round(-3).values
    )
    dim_customer = customers[[c for c in customers.columns if not c.startswith("sim_")]].copy()
    dim_customer["customer_since"] = dim_customer.customer_since.dt.date

    tables = {
        "dim_date": dim_date,
        "dim_customer": dim_customer,
        "dim_product": dim_product,
        "dim_production_line": dim_line,
        "fact_sales_order_line": order_lines,
        "fact_delivery": deliveries,
        "fact_invoice": invoices,
        "fact_payment": payments,
        "fact_dispute": disputes,
        "fact_inventory_monthly": inv_m,
        "fact_payables_monthly": pay_m,
        "fact_gl_revenue_monthly": gl_m,
    }
    for name, df in tables.items():
        df.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        print(f"  {name:<26} {len(df):>8,} rows")
    print(f"Done. Data cut-off: {END.date()}. Files in ./{args.out}")


if __name__ == "__main__":
    main()
