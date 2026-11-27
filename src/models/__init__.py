"""Forecasting models. Each one is a function model(context) -> {0.1, 0.5, 0.9} on the log scale.

src/models/context.py describes what a model receives; src/models/registry.py
lists the models the backtest and the forecast table run.
"""
