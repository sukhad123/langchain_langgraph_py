#!/usr/bin/env python
# coding: utf-8

# ##  vintelli_churn_prep
#
# null

# In[1]:


# COMMAND ----------
# Block 0 - Reset + imports + global params + active winery list + shared snapshot calendar (run once)

spark.catalog.clearCache()
spark.sql("CLEAR CACHE")

import mlflow
mlflow.autolog(disable=True)
mlflow.spark.autolog(disable=True)

spark.conf.set("spark.sql.parquet.datetimeRebaseModeInRead", "LEGACY")
spark.conf.set("spark.sql.parquet.int96RebaseModeInRead", "LEGACY")

from pyspark.sql import functions as F
from pyspark.sql import Window

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

import pandas as pd
import traceback

# --------------------------------
# EDIT THESE ONLY
# --------------------------------
RUN_ALL_WINERIES = True
SINGLE_WINERY_ID = "CCFF525F-901F-C489-6EC8-2B8F39B63E47"  # used only if RUN_ALL_WINERIES = False

OUTPUT_TABLE = "vintelli_churn_active_members"             # one big table across all wineries
RUN_LOG_TABLE = "vintelli_churn_run_log"                   # optional, per-winery run log

HORIZON_DAYS = 60
TRAIN_MONTHS_BACK = 48

CANCELLED_STATUS_ID = "93BAEA06-F122-444F-8C76-1318500D0C19"
MIN_VALID_DATE_STR = "1900-01-01"

DEBUG = False  # set True to print per-winery diagnostics

# --------------------------------
# Helpers
# --------------------------------
def clean_date(col):
    d = F.to_date(col)
    return F.when(d.isNotNull() & (d >= F.lit(MIN_VALID_DATE_STR)), d)

def require_cols(df, cols, name):
    missing = [c for c in cols if c.lower() not in {x.lower() for x in df.columns}]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
    return df

def first_existing_col(df, candidates):
    lower_to_actual = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_to_actual:
            return F.col(lower_to_actual[name.lower()])
    raise ValueError(f"No spend column found. Tried: {candidates}. Available: {df.columns}")

def actual_col_name(df, name):
    m = {c.lower(): c for c in df.columns}
    return m.get(name.lower())

def sum_if(cond, val_col):
    return F.sum(F.when(cond, val_col).otherwise(F.lit(0.0)))

def count_if(cond):
    return F.sum(F.when(cond, F.lit(1)).otherwise(F.lit(0)))

# --------------------------------
# Shared CartStatuses (small) and shared snapshots calendar (same for all wineries)
# --------------------------------
statuses = spark.table("CartStatuses")
statuses = require_cols(statuses, ["CartStatusID", "CartStatus"], "CartStatuses")
statuses_b = F.broadcast(statuses.select("CartStatusID", "CartStatus"))

today_py = pd.Timestamp.today().normalize()
start_py = (today_py - pd.DateOffset(months=TRAIN_MONTHS_BACK)).normalize()
end_py = (today_py - pd.Timedelta(days=HORIZON_DAYS)).normalize()

snapshots = pd.date_range(start=start_py, end=end_py, freq="M")
snapshots_df = spark.createDataFrame([(d.date(),) for d in snapshots], ["snapshot_dt"])
snapshots_b = F.broadcast(snapshots_df)

# --------------------------------
# Active winery list from Wineries table (isActive = 1)
# --------------------------------
wineries_raw = spark.table("Wineries")
wineries_raw = require_cols(wineries_raw, ["WineryID", "isActive"], "Wineries")

is_active_col = actual_col_name(wineries_raw, "isActive")
active_winery_ids = [
    r["WineryID"]
    for r in (
        wineries_raw
        .filter(F.col(is_active_col).cast("int") == 1)
        .select("WineryID")
        .distinct()
        .collect()
    )
]
active_winery_ids = sorted(active_winery_ids)

if RUN_ALL_WINERIES:
    WINERY_IDS = active_winery_ids
else:
    WINERY_IDS = [SINGLE_WINERY_ID]

print("HORIZON_DAYS:", HORIZON_DAYS, "| TRAIN_MONTHS_BACK:", TRAIN_MONTHS_BACK)
print("Active wineries to process:", len(WINERY_IDS))
print("Output table:", OUTPUT_TABLE)


# In[2]:


# COMMAND ----------
# Block 1 - Per-winery trainer + scorer (runs one winery end-to-end, writes winery-specific output)

def process_one_winery(winery_id: str, write_mode: str) -> dict:
    # -----------------------------
    # Load winery-filtered source tables
    # -----------------------------
    club_raw = spark.table("ClubMembers").filter(F.col("WineryID") == winery_id)
    carts_raw = spark.table("Carts").filter(F.col("WineryID") == winery_id)

    club_raw = require_cols(
        club_raw,
        ["ClubMemberID", "MemberID", "WineryID", "StartDate", "DateAdded", "EndDate", "CancelDate", "isActive"],
        "ClubMembers"
    )
    carts_raw = require_cols(
        carts_raw,
        ["CartID", "CartStatusID", "DateCompleted", "ClubMemberID", "MemberID"],
        "Carts"
    )

    date_modified_exists = "datemodified" in {c.lower() for c in club_raw.columns}

    club_clean = (
        club_raw
        .select(
            "ClubMemberID",
            "MemberID",
            "WineryID",
            "StartDate",
            "DateAdded",
            "EndDate",
            "CancelDate",
            "isActive",
            *([F.col(actual_col_name(club_raw, "DateModified")).alias("DateModified")] if date_modified_exists else [])
        )
        .withColumn("start_dt", clean_date(F.coalesce(F.col("StartDate"), F.col("DateAdded"))))
        .withColumn("end_dt_raw", clean_date(F.coalesce(F.col("CancelDate"), F.col("EndDate"))))
        .withColumn("is_active_flag", F.coalesce(F.col("isActive").cast("int"), F.lit(1)))
        .withColumn(
            "end_dt",
            F.coalesce(
                F.col("end_dt_raw"),
                F.when(
                    (F.col("is_active_flag") == 0) & F.col("end_dt_raw").isNull() & F.col("start_dt").isNotNull(),
                    clean_date(F.col("DateModified")) if date_modified_exists else F.lit(None).cast("date")
                )
            )
        )
        .select("ClubMemberID", "MemberID", "start_dt", "end_dt", "is_active_flag")
        .filter(F.col("MemberID").isNotNull())
        .filter(F.col("start_dt").isNotNull())
    )

    member_map = club_clean.select("ClubMemberID", "MemberID").dropDuplicates()

    SPEND_COL = first_existing_col(
        carts_raw,
        ["SubTotalSum", "SubTotal", "Subtotal", "OrderSubTotal", "OrderSubtotal", "OrderTotal"]
    )

    # Completed orders
    completed_orders = (
        carts_raw.alias("c")
        .join(statuses_b.alias("s"), on="CartStatusID", how="left")
        .filter(F.col("s.CartStatus") == F.lit("Completed Order"))
        .join(member_map.alias("m"), on="ClubMemberID", how="left")
        .select(
            F.coalesce(F.col("c.MemberID"), F.col("m.MemberID")).alias("MemberID"),
            F.col("c.CartID").alias("CartID"),
            clean_date(F.col("c.DateCompleted")).alias("order_dt"),
            SPEND_COL.cast("double").alias("spend_amt"),
            *([F.coalesce(F.col("c.isRefunded").cast("int"), F.lit(0)).alias("is_refunded")]
              if "isRefunded".lower() in {x.lower() for x in carts_raw.columns} else [])
        )
        .filter(F.col("MemberID").isNotNull())
        .filter(F.col("order_dt").isNotNull())
        .filter(F.col("spend_amt").isNotNull())
    )

    # Cancelled orders
    c_date_cols = []
    for nm in ["DateCompleted", "DateModified", "DateAdded"]:
        a = actual_col_name(carts_raw, nm)
        if a is not None:
            c_date_cols.append(a)
    if len(c_date_cols) == 0:
        raise ValueError("No usable cart date columns found for cancellations.")

    cancel_ts = F.coalesce(*[F.col(f"c.{a}") for a in c_date_cols])

    cancelled_orders = (
        carts_raw.alias("c")
        .join(statuses_b.alias("s"), on="CartStatusID", how="left")
        .filter(
            (F.col("c.CartStatusID") == F.lit(CANCELLED_STATUS_ID)) |
            (F.lower(F.col("s.CartStatus")).isin("canceled order", "cancelled order"))
        )
        .join(member_map.alias("m"), on="ClubMemberID", how="left")
        .select(
            F.coalesce(F.col("c.MemberID"), F.col("m.MemberID")).alias("MemberID"),
            F.col("c.CartID").alias("CartID"),
            clean_date(cancel_ts).alias("cancel_dt")
        )
        .filter(F.col("MemberID").isNotNull())
        .filter(F.col("cancel_dt").isNotNull())
    )

    # Cache only within this winery run, then unpersist at end
    club_clean.cache()
    completed_orders.cache()
    cancelled_orders.cache()

    # -----------------------------
    # Build member-month training set (winery-specific)
    # -----------------------------
    club_x = (
        club_clean
        .crossJoin(snapshots_b)
        .withColumn("future_dt", F.date_add(F.col("snapshot_dt"), F.lit(int(HORIZON_DAYS))))
        .withColumn("started_by_snap", F.when(F.col("start_dt") <= F.col("snapshot_dt"), F.lit(1)).otherwise(F.lit(0)))
        .withColumn(
            "active_snap",
            F.when(
                (F.col("start_dt") <= F.col("snapshot_dt")) &
                (F.col("end_dt").isNull() | (F.col("end_dt") > F.col("snapshot_dt"))),
                F.lit(1)
            ).otherwise(F.lit(0))
        )
        .withColumn(
            "active_future",
            F.when(
                (F.col("start_dt") <= F.col("future_dt")) &
                (F.col("end_dt").isNull() | (F.col("end_dt") > F.col("future_dt"))),
                F.lit(1)
            ).otherwise(F.lit(0))
        )
    )

    member_snap = (
        club_x
        .groupBy("snapshot_dt", "MemberID")
        .agg(
            F.countDistinct(F.when(F.col("started_by_snap") == 1, F.col("ClubMemberID"))).alias("membership_count"),
            F.sum("active_snap").alias("active_membership_count"),
            F.sum("active_future").alias("active_membership_future_count"),
            F.min(F.when(F.col("started_by_snap") == 1, F.col("start_dt"))).alias("first_membership_start_dt")
        )
        .withColumn("is_active_member", F.when(F.col("active_membership_count") > 0, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("is_active_member_future", F.when(F.col("active_membership_future_count") > 0, F.lit(1)).otherwise(F.lit(0)))
        .withColumn(
            "label",
            F.when((F.col("is_active_member") == 1) & (F.col("is_active_member_future") == 0), F.lit(1.0)).otherwise(F.lit(0.0))
        )
        .withColumn("tenure_days", F.datediff(F.col("snapshot_dt"), F.col("first_membership_start_dt")))
        .filter(F.col("is_active_member") == 1)
        .filter(F.col("tenure_days").isNotNull() & (F.col("tenure_days") >= 0))
    )

    label_counts = {r["label"]: r["count"] for r in member_snap.groupBy("label").count().collect()}
    if float(label_counts.get(1.0, 0)) == 0.0 or float(label_counts.get(0.0, 0)) == 0.0:
        # Clean up caches
        club_clean.unpersist()
        completed_orders.unpersist()
        cancelled_orders.unpersist()
        raise ValueError(f"{winery_id}: cannot train (need both classes). label_counts={label_counts}")

    # Completed orders up to snapshot
    orders_x = (
        completed_orders
        .join(member_snap.select("MemberID", "snapshot_dt"), on="MemberID", how="inner")
        .filter(F.col("order_dt") <= F.col("snapshot_dt"))
        .withColumn("days_ago", F.datediff(F.col("snapshot_dt"), F.col("order_dt")))
    )

    order_feats = (
        orders_x
        .groupBy("snapshot_dt", "MemberID")
        .agg(
            F.countDistinct("CartID").alias("order_count"),
            F.sum("spend_amt").alias("total_spent"),
            F.avg("spend_amt").alias("avg_order_value"),
            F.max("order_dt").alias("last_order_dt"),
            count_if(F.col("days_ago") <= 30).alias("orders_30d"),
            count_if(F.col("days_ago") <= 60).alias("orders_60d"),
            count_if(F.col("days_ago") <= 90).alias("orders_90d"),
            sum_if(F.col("days_ago") <= 30, F.col("spend_amt")).alias("spent_30d"),
            sum_if(F.col("days_ago") <= 60, F.col("spend_amt")).alias("spent_60d"),
            sum_if(F.col("days_ago") <= 90, F.col("spend_amt")).alias("spent_90d"),
            *([F.sum(F.col("is_refunded")).alias("refund_count")] if "is_refunded" in orders_x.columns else [])
        )
    )

    # Cancelled orders up to snapshot
    cancel_x = (
        cancelled_orders
        .join(member_snap.select("MemberID", "snapshot_dt"), on="MemberID", how="inner")
        .filter(F.col("cancel_dt") <= F.col("snapshot_dt"))
        .withColumn("days_ago", F.datediff(F.col("snapshot_dt"), F.col("cancel_dt")))
    )

    cancel_feats = (
        cancel_x
        .groupBy("snapshot_dt", "MemberID")
        .agg(
            F.countDistinct("CartID").alias("cancelled_order_count"),
            count_if(F.col("days_ago") <= 90).alias("cancelled_orders_90d")
        )
    )

    trainset = (
        member_snap
        .join(order_feats, on=["snapshot_dt", "MemberID"], how="left")
        .join(cancel_feats, on=["snapshot_dt", "MemberID"], how="left")
        .withColumn("days_since_last_order", F.when(F.col("last_order_dt").isNotNull(), F.datediff(F.col("snapshot_dt"), F.col("last_order_dt"))))
        .withColumn("orders_per_30d", F.when(F.col("tenure_days") > 0, F.col("order_count") / (F.col("tenure_days") / 30.0)))
        .withColumn("spend_per_30d", F.when(F.col("tenure_days") > 0, F.col("total_spent") / (F.col("tenure_days") / 30.0)))
    )

    feature_cols = [
        "membership_count",
        "tenure_days",
        "order_count",
        "total_spent",
        "avg_order_value",
        "days_since_last_order",
        "orders_30d", "orders_60d", "orders_90d",
        "spent_30d", "spent_60d", "spent_90d",
        "orders_per_30d",
        "spend_per_30d",
        "cancelled_order_count",
        "cancelled_orders_90d",
        "has_orders"
    ]
    if "refund_count" in trainset.columns:
        feature_cols.append("refund_count")

    fill_values = {
        "membership_count": 0,
        "tenure_days": 0,
        "order_count": 0,
        "total_spent": 0.0,
        "avg_order_value": 0.0,
        "days_since_last_order": 9999,
        "orders_30d": 0, "orders_60d": 0, "orders_90d": 0,
        "spent_30d": 0.0, "spent_60d": 0.0, "spent_90d": 0.0,
        "orders_per_30d": 0.0,
        "spend_per_30d": 0.0,
        "cancelled_order_count": 0,
        "cancelled_orders_90d": 0,
        "has_orders": 0,
        "refund_count": 0
    }

    trainset = trainset.fillna({k: v for k, v in fill_values.items() if k in trainset.columns})
    trainset = trainset.withColumn("has_orders", F.when(F.col("order_count") > 0, F.lit(1)).otherwise(F.lit(0)))

    # Time split by snapshot_dt within this winery
    snap_list = [r["snapshot_dt"] for r in trainset.select("snapshot_dt").distinct().orderBy("snapshot_dt").collect()]
    n = len(snap_list)
    if n >= 6:
        i_train = int(n * 0.70)
        i_val = int(n * 0.85)
        train_snaps = snap_list[:i_train]
        val_snaps = snap_list[i_train:i_val]
        test_snaps = snap_list[i_val:]
        df_train = trainset.filter(F.col("snapshot_dt").isin(train_snaps))
        df_val = trainset.filter(F.col("snapshot_dt").isin(val_snaps))
        df_test = trainset.filter(F.col("snapshot_dt").isin(test_snaps))
    else:
        df_train, df_val, df_test = trainset.randomSplit([0.70, 0.15, 0.15], seed=42)

    pos = df_train.filter(F.col("label") == 1.0).count()
    neg = df_train.filter(F.col("label") == 0.0).count()
    if pos == 0 or neg == 0:
        club_clean.unpersist()
        completed_orders.unpersist()
        cancelled_orders.unpersist()
        raise ValueError(f"{winery_id}: cannot train (pos={pos}, neg={neg}) after split.")

    total = pos + neg
    w_pos = float(total) / (2.0 * float(pos))
    w_neg = float(total) / (2.0 * float(neg))
    df_train = df_train.withColumn("weight", F.when(F.col("label") == 1.0, F.lit(w_pos)).otherwise(F.lit(w_neg)))

    mlflow.autolog(disable=True)
    mlflow.spark.autolog(disable=True)

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="keep")
    scaler = StandardScaler(inputCol="features", outputCol="scaled_features", withStd=True, withMean=False)

    lr = LogisticRegression(
        featuresCol="scaled_features",
        labelCol="label",
        probabilityCol="probability",
        weightCol="weight",
        maxIter=200,
        regParam=0.05,
        elasticNetParam=0.0
    )

    pipeline = Pipeline(stages=[assembler, scaler, lr])
    pipeline_model = pipeline.fit(df_train)

    def add_prob(df):
        return df.withColumn("churn_prob", vector_to_array("probability")[1])

    pred_val = add_prob(pipeline_model.transform(df_val))
    pred_test = add_prob(pipeline_model.transform(df_test))

    auc_pr_val = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR").evaluate(pred_val)
    auc_pr_test = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR").evaluate(pred_test)

    # Threshold selection (val): maximize F1
    thresholds = [x / 100.0 for x in range(5, 96, 5)]
    aggs = []
    for t in thresholds:
        tag = int(t * 100)
        aggs += [
            F.sum(F.when((F.col("label") == 1.0) & (F.col("churn_prob") >= F.lit(t)), 1).otherwise(0)).alias(f"tp_{tag}"),
            F.sum(F.when((F.col("label") == 0.0) & (F.col("churn_prob") >= F.lit(t)), 1).otherwise(0)).alias(f"fp_{tag}"),
            F.sum(F.when((F.col("label") == 1.0) & (F.col("churn_prob") <  F.lit(t)), 1).otherwise(0)).alias(f"fn_{tag}")
        ]

    counts = pred_val.select("label", "churn_prob").agg(*aggs).collect()[0].asDict()

    rows = []
    for t in thresholds:
        tag = int(t * 100)
        tp = int(counts[f"tp_{tag}"])
        fp = int(counts[f"fp_{tag}"])
        fn = int(counts[f"fn_{tag}"])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        rows.append((float(t), float(precision), float(recall), float(f1)))

    threshold_metrics = spark.createDataFrame(rows, ["threshold", "precision", "recall", "f1"]).orderBy(
        F.desc("f1"), F.desc("recall"), F.desc("precision")
    )
    best = threshold_metrics.first()
    THRESHOLD = float(best["threshold"])

    if DEBUG:
        print(winery_id, "PR_AUC(val/test) =", auc_pr_val, auc_pr_test, "THRESHOLD =", THRESHOLD)
        threshold_metrics.show(50, truncate=False)

    # Means for driver explanations (relative-to-mean contributions)
    feature_means = df_train.select([F.avg(F.col(c)).alias(c) for c in feature_cols]).collect()[0].asDict()

    # -----------------------------
    # Score ACTIVE members today (winery-specific output)
    # -----------------------------
    today = F.current_date()

    club_today = (
        club_clean
        .withColumn(
            "active_today",
            F.when(
                (F.col("start_dt") <= today) &
                (F.col("end_dt").isNull() | (F.col("end_dt") > today)) &
                (F.col("is_active_flag") == 1),
                F.lit(1)
            ).otherwise(F.lit(0))
        )
    )

    member_today_base = (
        club_today
        .groupBy("MemberID")
        .agg(
            F.countDistinct("ClubMemberID").alias("membership_count"),
            F.sum("active_today").alias("active_membership_count"),
            F.min("start_dt").alias("first_membership_start_dt")
        )
        .withColumn("is_active_member", F.when(F.col("active_membership_count") > 0, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("tenure_days", F.datediff(today, F.col("first_membership_start_dt")))
        .filter(F.col("is_active_member") == 1)
    )

    orders_today = (
        completed_orders
        .filter(F.col("order_dt") <= today)
        .withColumn("days_ago", F.datediff(today, F.col("order_dt")))
    )

    order_today_feats = (
        orders_today
        .groupBy("MemberID")
        .agg(
            F.countDistinct("CartID").alias("order_count"),
            F.sum("spend_amt").alias("total_spent"),
            F.avg("spend_amt").alias("avg_order_value"),
            F.max("order_dt").alias("last_order_dt"),
            count_if(F.col("days_ago") <= 30).alias("orders_30d"),
            count_if(F.col("days_ago") <= 60).alias("orders_60d"),
            count_if(F.col("days_ago") <= 90).alias("orders_90d"),
            sum_if(F.col("days_ago") <= 30, F.col("spend_amt")).alias("spent_30d"),
            sum_if(F.col("days_ago") <= 60, F.col("spend_amt")).alias("spent_60d"),
            sum_if(F.col("days_ago") <= 90, F.col("spend_amt")).alias("spent_90d"),
            *([F.sum(F.col("is_refunded")).alias("refund_count")] if "is_refunded" in orders_today.columns else [])
        )
    )

    cancel_today = (
        cancelled_orders
        .filter(F.col("cancel_dt") <= today)
        .withColumn("days_ago", F.datediff(today, F.col("cancel_dt")))
    )

    cancel_today_feats = (
        cancel_today
        .groupBy("MemberID")
        .agg(
            F.countDistinct("CartID").alias("cancelled_order_count"),
            count_if(F.col("days_ago") <= 90).alias("cancelled_orders_90d")
        )
    )

    score_df = (
        member_today_base
        .join(order_today_feats, on="MemberID", how="left")
        .join(cancel_today_feats, on="MemberID", how="left")
        .withColumn("LTV", F.coalesce(F.col("total_spent"), F.lit(0.0)))
        .withColumn("has_orders", F.when(F.col("order_count").isNotNull() & (F.col("order_count") > 0), F.lit(1)).otherwise(F.lit(0)))
        .withColumn("days_since_last_order_raw", F.when(F.col("last_order_dt").isNotNull(), F.datediff(today, F.col("last_order_dt"))))
        .withColumn("days_since_last_order", F.coalesce(F.col("days_since_last_order_raw"), F.lit(9999)))
        .withColumn("orders_per_30d", F.when(F.col("tenure_days") > 0, F.coalesce(F.col("order_count"), F.lit(0)) / (F.col("tenure_days") / 30.0)).otherwise(F.lit(0.0)))
        .withColumn("spend_per_30d", F.when(F.col("tenure_days") > 0, F.coalesce(F.col("total_spent"), F.lit(0.0)) / (F.col("tenure_days") / 30.0)).otherwise(F.lit(0.0)))
    )

    score_df = score_df.fillna({k: v for k, v in fill_values.items() if k in score_df.columns})

    for c in feature_cols:
        if c not in score_df.columns:
            score_df = score_df.withColumn(c, F.lit(fill_values.get(c, 0)))

    scored = (
        pipeline_model
        .transform(score_df)
        .withColumn("churn_prob", vector_to_array("probability")[1])
        .withColumn("churn_risk_pct", F.round(F.col("churn_prob") * 100, 2))
        .withColumn("churn_risk_flag", F.when(F.col("churn_prob") >= F.lit(THRESHOLD), 1).otherwise(0))
    )

    w_risk = Window.orderBy(F.desc("churn_prob"))
    scored = (
        scored
        .withColumn("risk_percentile", F.lit(1.0) - F.percent_rank().over(w_risk))
        .withColumn("risk_ntile", F.ntile(20).over(w_risk))
        .withColumn(
            "risk_tier",
            F.when(F.col("risk_ntile") == 1, "Top 5% - Critical")
             .when(F.col("risk_ntile") <= 2, "Top 10% - High")
             .when(F.col("risk_ntile") <= 4, "Top 20% - Medium")
             .otherwise("Low")
        )
    )

    # Top driver (relative-to-mean contribution)
    lr_model = pipeline_model.stages[-1]
    coeffs = lr_model.coefficients.toArray()

    scaler_model = pipeline_model.stages[1]
    std_arr = scaler_model.std.toArray()

    expl = scored
    for i, f in enumerate(feature_cols):
        mu = float(feature_means.get(f, 0.0))
        sd = float(std_arr[i]) if float(std_arr[i]) != 0.0 else 1.0
        expl = expl.withColumn(
            f"{f}_contrib",
            ((F.col(f).cast("double") - F.lit(mu)) / F.lit(sd)) * F.lit(float(coeffs[i]))
        )

    stack_expr = ", ".join([f"'{f}', {f}_contrib" for f in feature_cols])

    contribs = (
        expl
        .select(
            "MemberID",
            "has_orders",
            "membership_count",
            F.expr(f"stack({len(feature_cols)}, {stack_expr}) as (driver, contribution)")
        )
        .filter(F.col("contribution") > 0)
        .filter(~((F.col("driver") == F.lit("membership_count")) & (F.col("membership_count") <= 1)))
    )

    top_driver = (
        contribs
        .withColumn("rn", F.row_number().over(Window.partitionBy("MemberID").orderBy(F.desc("contribution"))))
        .filter(F.col("rn") == 1)
        .select("MemberID", "driver")
    )

    driver_map = {
        "membership_count": "Multiple memberships",
        "tenure_days": "Long tenure",
        "order_count": "Low purchase frequency",
        "total_spent": "Low lifetime spend",
        "avg_order_value": "Low average order value",
        "days_since_last_order": "Long time since last order",
        "orders_30d": "Low orders in last 30 days",
        "orders_60d": "Low orders in last 60 days",
        "orders_90d": "Low orders in last 90 days",
        "spent_30d": "Low spend in last 30 days",
        "spent_60d": "Low spend in last 60 days",
        "spent_90d": "Low spend in last 90 days",
        "orders_per_30d": "Low order rate (per 30 days)",
        "spend_per_30d": "Low spend rate (per 30 days)",
        "cancelled_order_count": "Many cancelled orders",
        "cancelled_orders_90d": "Recent cancelled orders",
        "has_orders": "No purchase history",
        "refund_count": "Frequent refunds",
    }
    mapping_expr = F.create_map(*[F.lit(x) for kv in driver_map.items() for x in kv])

    scored = (
        scored
        .join(top_driver, on="MemberID", how="left")
        .withColumn(
            "driver",
            F.when(F.col("has_orders") == 0, F.lit("has_orders"))
             .when(F.col("driver").isNull(), F.lit("no_strong_positive_driver"))
             .otherwise(F.col("driver"))
        )
        .withColumn(
            "top_risk_driver_business",
            F.when(F.col("has_orders") == 0, F.lit("No purchase history"))
             .when(F.col("driver") == "no_strong_positive_driver", F.lit("No dominant risk driver"))
             .otherwise(mapping_expr[F.col("driver")])
        )
    )

    # RFM (5 = best)
    purchasers = scored.filter(F.col("order_count") > 0)
    non_purchasers = scored.filter(F.col("order_count").isNull() | (F.col("order_count") == 0))

    w_R = Window.orderBy(F.col("days_since_last_order_raw").desc())
    w_F = Window.orderBy(F.col("order_count").asc())
    w_M = Window.orderBy(F.col("LTV").asc())

    purchasers = (
        purchasers
        .withColumn("R_Score", F.ntile(5).over(w_R))
        .withColumn("F_Score", F.ntile(5).over(w_F))
        .withColumn("M_Score", F.ntile(5).over(w_M))
        .withColumn("RFM_Score", F.col("R_Score") + F.col("F_Score") + F.col("M_Score"))
        .withColumn(
            "RFM_Segment",
            F.when(F.col("RFM_Score") >= 12, "Gold")
             .when(F.col("RFM_Score") >= 8, "Silver")
             .otherwise("Bronze")
        )
    )

    non_purchasers = (
        non_purchasers
        .withColumn("R_Score", F.lit(0))
        .withColumn("F_Score", F.lit(0))
        .withColumn("M_Score", F.lit(0))
        .withColumn("RFM_Score", F.lit(0))
        .withColumn("RFM_Segment", F.lit("No Purchase"))
    )

    final_active = (
        purchasers.unionByName(non_purchasers, allowMissingColumns=True)
        .withColumn("WineryID", F.lit(winery_id))
    )

    df_out = final_active.select(
        "WineryID",
        "MemberID",
        "is_active_member",
        "churn_prob",
        "churn_risk_pct",
        "churn_risk_flag",
        "risk_percentile",
        "risk_tier",
        "driver",
        "top_risk_driver_business",
        "membership_count",
        "tenure_days",
        "LTV",
        "order_count",
        "cancelled_order_count",
        "cancelled_orders_90d",
        "last_order_dt",
        "days_since_last_order",
        "R_Score",
        "F_Score",
        "M_Score",
        "RFM_Score",
        "RFM_Segment"
    )

    writer = df_out.write.format("delta").mode(write_mode)
    if write_mode == "overwrite":
        writer = writer.option("overwriteSchema", "true")
    writer.saveAsTable(OUTPUT_TABLE)

    # cleanup
    club_clean.unpersist()
    completed_orders.unpersist()
    cancelled_orders.unpersist()

    return {
        "WineryID": winery_id,
        "write_mode": write_mode,
        "pr_auc_val": float(auc_pr_val),
        "pr_auc_test": float(auc_pr_test),
        "threshold": float(THRESHOLD),
        "label_pos": int(label_counts.get(1.0, 0)),
        "label_neg": int(label_counts.get(0.0, 0)),
    }


# In[3]:


# COMMAND ----------
# Block 2 - Run ALL active wineries, append winery-specific outputs into ONE table

from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType

run_log = []
wrote_any = False

for wid in WINERY_IDS:
    try:
        mode = "overwrite" if not wrote_any else "append"
        metrics = process_one_winery(wid, mode)
        wrote_any = True
        run_log.append((
            metrics["WineryID"],
            "SUCCESS",
            metrics["write_mode"],
            metrics["pr_auc_val"],
            metrics["pr_auc_test"],
            metrics["threshold"],
            metrics["label_pos"],
            metrics["label_neg"],
            None
        ))
        print("OK", wid, "mode=", mode, "pr_auc_test=", metrics["pr_auc_test"], "thr=", metrics["threshold"])
    except Exception as e:
        err = str(e)
        run_log.append((
            wid,
            "FAIL",
            None,
            None,
            None,
            None,
            None,
            None,
            err[:2000]
        ))
        print("FAIL", wid, err[:200])

log_schema = StructType([
    StructField("WineryID", StringType(), True),
    StructField("status", StringType(), True),
    StructField("write_mode", StringType(), True),
    StructField("pr_auc_val", DoubleType(), True),
    StructField("pr_auc_test", DoubleType(), True),
    StructField("threshold", DoubleType(), True),
    StructField("label_pos", IntegerType(), True),
    StructField("label_neg", IntegerType(), True),
    StructField("error", StringType(), True),
])

log_df = spark.createDataFrame(run_log, schema=log_schema)

log_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(RUN_LOG_TABLE)

print("Done. Output table:", OUTPUT_TABLE)
print("Run log table:", RUN_LOG_TABLE)
log_df.groupBy("status").count().show()
