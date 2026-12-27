#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_equal7d.py — PRIMARY panel builder: equal seven-day windows (V6.5).

This script builds the cleaned and balanced panels from the official KuaiLive raw CSVs,
assigning behavior records to three strictly equal 7-day windows (Beijing-time day boundaries):

  wave1 = [2025-05-05 00:00 +08:00, 2025-05-12 00:00 +08:00)  (7d)
  wave2 = [2025-05-12 00:00 +08:00, 2025-05-19 00:00 +08:00)  (7d)
  wave3 = [2025-05-19 00:00 +08:00, 2025-05-26 00:00 +08:00)  (7d)

The historical unequal windows (6d8h / 7d / 7d16h) are sensitivity analyses only.
This primary output does not alter any frozen expected result.

Row-existence, aggregation and derived-column rules match the historical panel builder.

Usage:
    python scripts/build_equal7d.py --raw-dir /path/to/KuaiLive --out-dir /path/to/out
Writes kuailive_panel_cleaned.csv and kuailive_panel_balanced.csv to --out-dir.
"""
import argparse
import datetime
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", required=True, help="Directory with official KuaiLive CSVs (click/like/comment/gift/user).")
    ap.add_argument("--out-dir", required=True, help="Directory to write equal-7d cleaned and balanced panels.")
    return ap.parse_args()


def build_wave_bounds():
    s0 = datetime.datetime(2025, 5, 5, tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp() * 1000
    w2 = s0 + 7 * 86400 * 1000   # 2025-05-12 00:00 +08:00
    w3 = s0 + 14 * 86400 * 1000  # 2025-05-19 00:00 +08:00
    w4 = s0 + 21 * 86400 * 1000  # 2025-05-26 00:00 +08:00
    return s0, w2, w3, w4


def wave_of(ts, s0, w2, w3, w4):
    return np.where(ts < s0, 0, np.where(ts < w2, 1, np.where(ts < w3, 2, np.where(ts < w4, 3, 0))))


def agg_behavior(raw_dir, fname, s0, w2, w3, w4):
    cols = ["user_id", "timestamp", "streamer_id"]
    if fname == "gift":
        cols.append("gift_price")
    if fname == "click":
        cols.append("watch_live_time")
    d = pd.read_csv(os.path.join(raw_dir, f"{fname}.csv"), usecols=cols)
    d["wave"] = wave_of(d.timestamp.values, s0, w2, w3, w4)
    dd = d[d.wave > 0]
    g = dd.groupby(["user_id", "wave"])
    if fname == "click":
        return g.agg(click_count=("streamer_id", "size"),
                     click_streamer_nunique=("streamer_id", "nunique"),
                     watch_time_total=("watch_live_time", "sum"),
                     watch_time_mean=("watch_live_time", "mean"),
                     watch_time_median=("watch_live_time", "median")).reset_index()
    if fname == "gift":
        return g.agg(gift_count=("streamer_id", "size"),
                     gift_amount_total=("gift_price", "sum"),
                     gift_streamer_nunique=("streamer_id", "nunique")).reset_index()
    return g.agg(**{f"{fname}_count": ("streamer_id", "size"),
                    f"{fname}_streamer_nunique": ("streamer_id", "nunique")}).reset_index()


def main():
    args = parse_args()
    s0, w2, w3, w4 = build_wave_bounds()
    os.makedirs(args.out_dir, exist_ok=True)

    click = agg_behavior(args.raw_dir, "click", s0, w2, w3, w4)
    like = agg_behavior(args.raw_dir, "like", s0, w2, w3, w4)
    comm = agg_behavior(args.raw_dir, "comment", s0, w2, w3, w4)
    gift = agg_behavior(args.raw_dir, "gift", s0, w2, w3, w4)

    # Certified convention: no click in wave -> watch mean/median NaN.
    for c in ["watch_time_mean", "watch_time_median"]:
        click.loc[click.click_count == 0, c] = np.nan

    panel = (click.merge(like, on=["user_id", "wave"], how="outer")
                  .merge(comm, on=["user_id", "wave"], how="outer")
                  .merge(gift, on=["user_id", "wave"], how="outer"))
    for c in ["like_count", "like_streamer_nunique", "comment_count", "comment_streamer_nunique",
              "gift_count", "gift_amount_total", "gift_streamer_nunique"]:
        if c not in panel:
            panel[c] = np.nan
    count_cols = ["click_count", "like_count", "comment_count", "gift_count",
                  "gift_amount_total", "watch_time_total"]
    sn_cols = ["click_streamer_nunique", "like_streamer_nunique",
               "comment_streamer_nunique", "gift_streamer_nunique"]
    for c in count_cols + sn_cols:
        panel[c] = panel[c].fillna(0.0)

    panel["total_interaction"] = panel.click_count + panel.like_count + panel.comment_count + panel.gift_count
    panel["shallow_count"] = panel.click_count + panel.like_count
    panel["deep_count"] = panel.comment_count + panel.gift_count
    panel["psi"] = panel.total_interaction
    panel["idi"] = panel.deep_count / panel.total_interaction
    panel["ln_gift_amount"] = np.log(panel.gift_amount_total + 1)
    panel["ln_psi"] = np.log(panel.total_interaction + 1)

    user = pd.read_csv(os.path.join(args.raw_dir, "user.csv"))
    panel = panel.merge(user, on="user_id", how="inner")

    target_cols = ["user_id", "wave", "click_count", "like_count", "comment_count",
                   "gift_count", "gift_amount_total", "click_streamer_nunique",
                   "comment_streamer_nunique", "gift_streamer_nunique",
                   "watch_time_total", "watch_time_mean", "watch_time_median",
                   "shallow_count", "deep_count", "total_interaction", "psi", "idi",
                   "ln_gift_amount", "ln_psi", "age", "gender", "country",
                   "device_brand", "device_price", "reg_timestamp", "fans_num",
                   "follow_num", "first_watch_live_timestamp", "accu_watch_live_cnt",
                   "accu_watch_live_duration", "is_live_streamer", "is_photo_author",
                   "onehot_feat0", "onehot_feat1", "onehot_feat2", "onehot_feat3",
                   "onehot_feat4", "onehot_feat5", "onehot_feat6"]
    panel = panel[target_cols]

    cleaned = panel.sort_values(["user_id", "wave"]).reset_index(drop=True)
    cleaned_path = os.path.join(args.out_dir, "kuailive_panel_cleaned.csv")
    cleaned.to_csv(cleaned_path, index=False)

    nper = panel.groupby("user_id").wave.nunique()
    bal_users = nper[nper == 3].index
    balanced = (panel[panel.user_id.isin(bal_users)]
                .sort_values(["user_id", "wave"]).reset_index(drop=True))
    balanced_path = os.path.join(args.out_dir, "kuailive_panel_balanced.csv")
    balanced.to_csv(balanced_path, index=False)

    print(f"EQUAL7D cleaned  : {cleaned.shape} users={cleaned.user_id.nunique()} -> {cleaned_path}")
    print(f"EQUAL7D balanced : {balanced.shape} users={balanced.user_id.nunique()} -> {balanced_path}")
    print(f"EQUAL7D bounds ms: s0={int(s0)} w2={int(w2)} w3={int(w3)} w4={int(w4)}")


if __name__ == "__main__":
    main()
