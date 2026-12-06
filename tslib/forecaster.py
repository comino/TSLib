"""Forecaster: fit a model on a table of series and forecast the steps after its end. Not built yet."""
import pandas as pd


class Forecaster:
    def __init__(self, name, pred_len, **settings):
        self.patience, self.settings, self.validation_error = None, settings, 1.0

    def fit(self, frame, validation=0.2):
        return self

    def predict(self, frame=None):
        return pd.DataFrame()

    def save(self, folder):
        pass

    @classmethod
    def load(cls, folder, device='cpu'):
        return cls('', 0)
