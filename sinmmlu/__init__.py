"""Sinhala MMLU shared task (ICTer 2026) - shared library code.

Every entry script (predict.py, evaluate.py, train.py, tools/*) imports from
here, so training and inference always use exactly the same data loading and
prompt building.
"""

__version__ = "0.1.0"
