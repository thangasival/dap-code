"""Leakage-safe feature construction for the Olist decision-authority study.

Decision time for every order = carrier handoff (order_delivered_carrier_date).
Only information known at that instant is used. Historical outcome statistics
(seller / route late rates) are computed from orders whose *delivery outcome was
already observed* before the focal order's handoff time.
"""
import numpy as np, pandas as pd

import os
P = os.environ.get("OLIST_DIR", "data/olist/").rstrip("/\\") + "/"

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371.0 * 2*np.arcsin(np.sqrt(a))

def past_outcome_stats(df, key, t_query="t_dec", t_known="t_out", y="late", prior=0.07, m=20):
    """For each row, count and late rate of earlier orders with the same key whose
    outcome time t_known < this row's t_query. Smoothed toward `prior` with strength m."""
    out_n = np.zeros(len(df)); out_r = np.full(len(df), prior)
    for k, g in df.groupby(key, sort=False):
        known = g.sort_values(t_known)
        tk = known[t_known].values; yk = known[y].values.cumsum()
        idx = np.searchsorted(tk, g[t_query].values, side="left")   # strictly earlier outcomes
        n = idx.astype(float); s = np.where(idx > 0, yk[np.maximum(idx-1, 0)], 0.0)
        pos = df.index.get_indexer(g.index)
        out_n[pos] = n; out_r[pos] = (s + prior*m) / (n + m)
    return out_n, out_r

def build(include_undelivered=False):
    """include_undelivered: also keep orders handed to the carrier but never delivered, labelled late
    (sensitivity analysis). Outcome reveal time t_out = min(delivery time, promised date + 1 day):
    an order is known to be late as soon as its promised date has passed undelivered."""
    ts = ['order_purchase_timestamp','order_approved_at','order_delivered_carrier_date',
          'order_delivered_customer_date','order_estimated_delivery_date']
    o  = pd.read_csv(P+"olist_orders_dataset.csv", parse_dates=ts)
    it = pd.read_csv(P+"olist_order_items_dataset.csv", parse_dates=['shipping_limit_date'])
    pr = pd.read_csv(P+"olist_products_dataset.csv"); se = pd.read_csv(P+"olist_sellers_dataset.csv")
    cu = pd.read_csv(P+"olist_customers_dataset.csv"); pay = pd.read_csv(P+"olist_order_payments_dataset.csv")
    geo = pd.read_csv(P+"olist_geolocation_dataset.csv")
    tr = pd.read_csv(P+"product_category_name_translation.csv")

    d = o[o.order_status == "delivered"].dropna(subset=ts).copy()
    d = d[(d.order_delivered_carrier_date >= d.order_purchase_timestamp) &
          (d.order_delivered_carrier_date <= d.order_delivered_customer_date)]
    d["undelivered"] = 0
    if include_undelivered:
        u = o[(o.order_status != "delivered") & o.order_delivered_carrier_date.notna()].dropna(
            subset=['order_purchase_timestamp','order_approved_at','order_estimated_delivery_date']).copy()
        u = u[u.order_delivered_carrier_date >= u.order_purchase_timestamp]; u["undelivered"] = 1
        d = pd.concat([d, u], ignore_index=True)
    est_next = d.order_estimated_delivery_date.dt.normalize() + pd.Timedelta(days=1)
    d["late"] = np.where(d.undelivered == 1, 1, (d.order_delivered_customer_date.dt.normalize() >
                 d.order_estimated_delivery_date.dt.normalize()).astype(int))
    d["t_dec"] = d.order_delivered_carrier_date          # decision time
    d["t_deliv"] = d.order_delivered_customer_date
    d["t_out"] = d.order_delivered_customer_date.where(d.late == 0, est_next)   # time outcome becomes known

    # --- order items, products, sellers --------------------------------------------
    it = it.merge(pr, on="product_id", how="left").merge(se, on="seller_id", how="left")
    it["vol_cm3"] = it.product_length_cm*it.product_height_cm*it.product_width_cm
    it = it.merge(tr, on="product_category_name", how="left")
    it["cat"] = it.product_category_name_english.fillna("unknown")
    agg = it.groupby("order_id").agg(
        n_items=("order_item_id","size"), n_sellers=("seller_id","nunique"), n_products=("product_id","nunique"),
        price=("price","sum"), freight=("freight_value","sum"), weight_g=("product_weight_g","sum"),
        vol_cm3=("vol_cm3","sum"), photos=("product_photos_qty","mean"), desc_len=("product_description_lenght","mean"),
        ship_limit=("shipping_limit_date","max"))
    main = (it.sort_values("price", ascending=False).drop_duplicates("order_id")
              .set_index("order_id")[["seller_id","seller_zip_code_prefix","seller_state","cat"]])
    d = d.join(agg, on="order_id").join(main, on="order_id")
    d = d.merge(cu[["customer_id","customer_zip_code_prefix","customer_state"]], on="customer_id", how="left")
    py = pay.groupby("order_id").agg(pay_type=("payment_type", lambda s: s.mode().iat[0]),
                                     installments=("payment_installments","max"), pay_value=("payment_value","sum"))
    d = d.join(py, on="order_id")

    # --- geography ---------------------------------------------------------------------
    g = geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat","geolocation_lng"]].median()
    d = d.join(g.rename(columns={"geolocation_lat":"s_lat","geolocation_lng":"s_lng"}), on="seller_zip_code_prefix")
    d = d.join(g.rename(columns={"geolocation_lat":"c_lat","geolocation_lng":"c_lng"}), on="customer_zip_code_prefix")
    d["dist_km"] = haversine(d.s_lat, d.s_lng, d.c_lat, d.c_lng)
    d["same_state"] = (d.seller_state == d.customer_state).astype(int)
    d["route"] = d.seller_state.astype(str) + ">" + d.customer_state.astype(str)

    # --- timing known at handoff -------------------------------------------------------
    h = 3600.0
    d["h_purchase_to_approve"] = (d.order_approved_at - d.order_purchase_timestamp).dt.total_seconds()/h
    d["h_approve_to_carrier"]  = (d.order_delivered_carrier_date - d.order_approved_at).dt.total_seconds()/h
    d["d_promised_lead"]       = (d.order_estimated_delivery_date - d.order_purchase_timestamp).dt.total_seconds()/86400
    d["d_slack_at_handoff"]    = (d.order_estimated_delivery_date - d.order_delivered_carrier_date).dt.total_seconds()/86400
    d["h_handoff_vs_limit"]    = (d.order_delivered_carrier_date - d.ship_limit).dt.total_seconds()/h
    # timestamp anomaly: approval recorded after carrier hand-off -> approval not known at decision time
    anom = d.order_approved_at > d.order_delivered_carrier_date
    d["ts_anomaly"] = anom.astype(int)
    d.loc[anom, ["h_purchase_to_approve", "h_approve_to_carrier"]] = np.nan
    d["purchase_dow"] = d.order_purchase_timestamp.dt.dayofweek
    d["handoff_dow"]  = d.order_delivered_carrier_date.dt.dayofweek
    d["handoff_hour"] = d.order_delivered_carrier_date.dt.hour
    d["purchase_month"] = d.order_purchase_timestamp.dt.month

    # --- strictly-past outcome statistics (no look-ahead) -------------------------------
    d = d.sort_values("t_dec").reset_index(drop=True)
    d["seller_past_n"], d["seller_past_late"] = past_outcome_stats(d, "seller_id")
    d["route_past_n"],  d["route_past_late"]  = past_outcome_stats(d, "route")
    d["cstate_past_n"], d["cstate_past_late"] = past_outcome_stats(d, "customer_state")
    # recent system load: orders handed off in the previous 7 days
    tday = d.t_dec.dt.floor("D"); cnt = tday.value_counts().sort_index()
    roll = cnt.rolling("7D", closed="left").sum()
    d["load_7d"] = tday.map(roll).fillna(0).values

    d["pm"] = d.order_purchase_timestamp.dt.to_period("M").astype(str)
    d["decision_day"] = tday.dt.date.astype(str)
    return d

FEATURES_NUM = ["n_items","n_sellers","n_products","price","freight","weight_g","vol_cm3","photos","desc_len",
                "installments","pay_value","dist_km","same_state","h_purchase_to_approve","h_approve_to_carrier",
                "d_promised_lead","d_slack_at_handoff","h_handoff_vs_limit","purchase_dow","handoff_dow",
                "handoff_hour","purchase_month","seller_past_n","seller_past_late","route_past_n",
                "route_past_late","cstate_past_n","cstate_past_late","load_7d"]
FEATURES_CAT = ["seller_state","customer_state","cat","pay_type"]
