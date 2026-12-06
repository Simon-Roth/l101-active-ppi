"""Active prediction-powered human evaluation for machine translation (L101 project).

    data       one MQM test set as plain arrays (WMT22, and WMT23 and WMT24 across years); the two WMT22 test
               pairs stay sealed
    estimator  the weighted PPI++ estimate of the system differences, its variance, and the metric error R
    sampling   sampling probabilities from a score, and the annotations a sampling rule saves
    signals    four label-free generic signals per segment (length, MetricAvg, MetricVar, diversity)
    errors     severity ratio (other-metrics table) and confirmation of major errors across repeat annotations
    predictor  the log-linear predictor of the metric error, fitted on the development pair, and what it finds
    evaluate   segment and whole-document replay, selection without weights, document bootstrap intervals
    agreement  blind human check: worksheets, Fisher and equal-length Mantel-Haenszel tests, agreement with MQM
    figures    numbers, tables and figures on their way into the paper
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "mt-metrics-eval-v2"
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
