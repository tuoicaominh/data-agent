import pytest

from app.services.health_metrics import compute_health_metrics


def test_health_metrics_clean_dataset_scores_high():
    job = {"actions": [{"affected_rows": 2}]}
    quality = {"quality_issues": [], "suspicious_total": 0}
    stats = {
        "columns": [
            {
                "column_name": "Price",
                "statistics": {"valid_count": 100, "missing_count": 0, "mean": 50.0, "std": 5.0, "min": 40, "max": 60},
            }
        ]
    }
    res = compute_health_metrics(job, quality, stats)
    assert res["health_score"] == 100
    assert res["health_grade"] == "Tốt"
    assert res["high_volatility_columns"] == 0
    assert res["signals"] == []


def test_health_metrics_detects_high_volatility_and_missing():
    job = {"actions": [{"affected_rows": 15}]}
    quality = {
        "quality_issues": [
            {"column_name": "Age", "issue_type": "MISSING_VALUE", "issue_count": 25, "issue_rate": 0.25}
        ],
        "suspicious_total": 25,
    }
    stats = {
        "columns": [
            {
                "column_name": "Revenue",
                "statistics": {"valid_count": 80, "missing_count": 20, "mean": 100.0, "std": 150.0, "min": 1, "max": 1000},
            }
        ]
    }
    res = compute_health_metrics(job, quality, stats)
    assert res["health_score"] < 80
    assert res["high_volatility_columns"] == 1
    categories = {s["category"] for s in res["signals"]}
    assert {"quality", "completeness", "volatility"}.issubset(categories)
    # High severity signals should be sorted first
    assert res["signals"][0]["severity"] == "high"


def test_ml_analyzer_if_pandas_installed():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from app.services.ml_analyzer import query_dataframe, run_ml_deep_analysis

    df = pd.DataFrame(
        {
            "category": ["A", "A", "B", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
            "x": [10, 11, 12, 13, 14, 15, 11, 12, 13, 14, 12, 500],
            "y": [20, 22, 24, 26, 28, 30, 22, 24, 26, 28, 24, 1000],
        }
    )
    ml = run_ml_deep_analysis(df, contamination=0.1)
    assert ml["ml_anomalies"]["enabled"] is True
    assert ml["ml_anomalies"]["anomaly_count"] >= 1
    assert len(ml["strong_correlations"]) >= 1

    q = query_dataframe(df, group_by="category", metric_column="x", agg="sum")
    assert q["group_by"] == "category"
    assert len(q["results"]) == 2
