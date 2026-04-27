"""
Transformadores personalizados del pipeline de fraude bancario.
Este módulo debe ser importable tanto desde los notebooks como desde app/app.py,
ya que los objetos se serializan dentro del pipeline guardado en modelo_final.pkl.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class HourFeatureAdder(BaseEstimator, TransformerMixin):
    """Agrega la columna 'Hour' derivada de 'Time' (hora del día, 0-23).

    Se aplica como primer paso del pipeline, antes del escalado.
    La variable Hour captura patrones temporales de fraude detectados en el EDA:
    ciertos horarios concentran más actividad fraudulenta.

    Params
    ------
    Ninguno. El transformer es stateless (no aprende nada en fit).
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["Hour"] = (X["Time"] / 3600).astype(int) % 24
        return X
