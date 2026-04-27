# Detección de Fraude Bancario con Machine Learning

Proyecto end-to-end de detección de transacciones fraudulentas usando técnicas de ML sobre datos reales de tarjetas de crédito. Incluye EDA, preprocesamiento, entrenamiento de múltiples modelos, optimización de threshold y una app interactiva desplegada con Streamlit.

---

## Demo

![Dashboard](notebooks/plot_curvas.png)

---

## Resultados finales (test set — datos no vistos)

| Métrica | Valor |
|---|---|
| AUC-ROC | **0.9841** |
| PR-AUC | **0.8746** |
| Precision (fraude) | 0.8913 |
| Recall (fraude) | **0.8367** |
| F1 (fraude) | 0.8632 |
| Threshold optimizado | 0.68 |

> El modelo detecta **8 de cada 10 fraudes** con una precisión del 89%.

---

## El problema

El fraude con tarjetas de crédito representa pérdidas de miles de millones de dólares anuales. Detectarlo de forma automática es uno de los problemas más relevantes en la industria financiera, y tiene una dificultad técnica central: el dataset es **extremadamente desbalanceado** — solo el 0.17% de las transacciones son fraude.

Esto hace que métricas tradicionales como accuracy sean engañosas: un modelo que siempre predice "legítima" tendría 99.83% de accuracy pero sería completamente inútil.

---

## Dataset

**Credit Card Fraud Detection** — ULB Machine Learning Group ([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud))

- 284,807 transacciones reales de tarjetas europeas (septiembre 2013)
- **V1–V28**: componentes PCA anonimizadas para proteger la privacidad de los titulares
- **Time**: segundos transcurridos desde la primera transacción del dataset
- **Amount**: monto de la transacción en euros
- **Class**: target — `1` = fraude, `0` = legítima

> El archivo `creditcard.csv` (144 MB) no está incluido en este repositorio. Descargarlo desde Kaggle y colocarlo en `data/`.

---

## Pipeline del proyecto

```
EDA  →  Preprocesamiento  →  Modelado  →  Threshold tuning  →  App Streamlit
```

### 1. EDA (`notebooks/01_eda_fraude_bancario.ipynb`)
- Análisis del desbalance de clases (1 fraude por cada 577 transacciones legítimas)
- Distribución de Amount y Time por clase
- Variables más discriminantes: **V4, V11, V12, V14, V17** muestran la mayor diferencia entre fraudes y legítimas
- Los fraudes tienden a montos menores — los defraudadores evitan importes altos para no levantar sospechas

### 2. Preprocesamiento (`notebooks/02_preprocesamiento_fraude.ipynb`)
- Split estratificado (80/20) para mantener la proporción de fraudes en train y test
- `RobustScaler` sobre Amount, Time y Hour (resistente a outliers extremos en Amount)
- `HourFeatureAdder`: feature de ingeniería derivado de Time que captura la hora del día (0–23), donde se detectaron patrones temporales de fraude en el EDA
- `SMOTE` con `sampling_strategy=0.1` aplicado **solo dentro del train set** para evitar data leakage — genera ejemplos sintéticos de fraude hasta un ratio 10:1

### 3. Modelado (`notebooks/03_modelos_fraude.ipynb`)

| Modelo | AUC-ROC | PR-AUC | F1 (fraude) |
|---|---|---|---|
| Logistic Regression (baseline) | — | — | 0.47 |
| Random Forest | — | — | 0.82 |
| **XGBoost** | **0.9841** | **0.8746** | **0.8632** |

Validación cruzada 5-fold sobre el train set: `AUC-ROC = 0.9827 ± 0.0069`, `PR-AUC = 0.8450 ± 0.0226` — resultados estables, no casuales.

### 4. Threshold tuning
El threshold de clasificación se optimiza sobre el **validation set** (separado del test), buscando el punto que maximiza F1. El threshold óptimo resultó en **0.68**, priorizando recall sobre precision: un fraude no detectado (falso negativo) implica pérdida económica real; una alerta falsa (falso positivo) solo genera molestia al cliente.

---

## Decisiones técnicas

| Decisión | Alternativa descartada | Motivo |
|---|---|---|
| RobustScaler | StandardScaler | Resistente a outliers extremos en Amount |
| SMOTE (10:1) | SMOTE (1:1) | Oversampling agresivo puede generar overfitting |
| SMOTE solo en train | SMOTE global | Evita data leakage al test set |
| XGBoost | Random Forest | Superior en PR-AUC con datos tabulares desbalanceados |
| Threshold en validation set | Threshold en test set | Evita optimismo sesgado en la evaluación final |
| PR-AUC como métrica principal | Accuracy / AUC-ROC | Más informativa con desbalance severo |

---

## Estructura del repositorio

```
fraude-bancario-ml/
├── data/
│   └── creditcard.csv          ← descargar de Kaggle (no incluido, 144 MB)
├── notebooks/
│   ├── 01_eda_fraude_bancario.ipynb
│   ├── 02_preprocesamiento_fraude.ipynb
│   └── 03_modelos_fraude.ipynb
├── app/
│   └── app.py                  ← app Streamlit
├── transformers.py             ← HourFeatureAdder (necesario para cargar el .pkl)
├── modelo_final.pkl            ← pipeline + threshold + métricas serializados
├── requirements_1.txt
└── .gitignore
```

---

## Cómo correr el proyecto

### 1. Clonar el repositorio

```bash
git clone https://github.com/facuizcoo/fraude-bancario-ml.git
cd fraude-bancario-ml
```

### 2. Instalar dependencias

```bash
pip install -r requirements_1.txt
```

### 3. Descargar el dataset

Descargar `creditcard.csv` desde [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) y colocarlo en `data/`.

### 4. (Opcional) Reentrenar el modelo

Correr los notebooks en orden:
```
01_eda_fraude_bancario.ipynb
02_preprocesamiento_fraude.ipynb
03_modelos_fraude.ipynb
```

### 5. Correr la app

```bash
python -m streamlit run app/app.py
```

---

## App Streamlit

La app tiene cuatro secciones:

- **Inicio**: métricas del modelo y descripción del pipeline
- **Predecir transacción**: formulario para analizar una transacción con gauge de probabilidad de fraude. Permite cargar ejemplos reales del dataset (legítimos o fraudulentos) o ingresar valores manualmente
- **Dashboard del modelo**: curvas ROC y Precision-Recall, matriz de confusión, distribución de probabilidades predichas y feature importance — todo calculado sobre el test set en tiempo real
- **Sobre el proyecto**: contexto, decisiones técnicas y stack

---

## Stack tecnológico

`Python` · `Pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `imbalanced-learn` · `Streamlit` · `Plotly` · `Matplotlib` · `Seaborn`
