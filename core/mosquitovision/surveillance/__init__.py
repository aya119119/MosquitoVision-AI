"""Surveillance intelligence (Layer 2): coverage, transparent prioritisation and its evaluation.

    coverage.py   what is known about each 0.5 degree cell: how much it was surveyed, which genera were recorded, when
    evidence.py   observations made through the platform: expert-confirmed ones count, unverified AI ones only flag
    priority.py   the documented, configurable priority score with its reasons
    evaluate.py   temporal evaluation against baselines (python -m mosquitovision.surveillance.evaluate)

Priorities answer "where could more surveillance be informative?". They are NOT mosquito presence, abundance,
disease risk or outbreak predictions. Layer 1 (the image models) is used only through its saved outputs.
"""
