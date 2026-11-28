"""Active prediction-powered human evaluation for machine translation (L101 project).

    data       one WMT22 language pair with MQM scores as plain arrays; the two test pairs stay sealed
    estimator  the weighted PPI++ estimate of the system differences, its variance, and the metric error R
    sampling   sampling probabilities from a score, and the annotations a sampling rule saves
    signals    label-free signals per segment: four generic ones and three error-type detectors
    errors     what the metric registers of each MQM error type, and how well detectors find the types
    predictor  the log-linear predictor of the metric error, fitted on the development pair, and what it finds
    evaluate   replaying a campaign: sampling strategies, selection without weights, bootstrap intervals
    agreement  labels of texts by a language model and a human reader: agreement, rates at equal length
    figures    numbers, tables and figures on their way into the paper
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "mt-metrics-eval-v2"
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
