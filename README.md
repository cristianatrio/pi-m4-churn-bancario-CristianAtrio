# PI M4 · Predicción de fuga de clientes bancarios (churn)

**Notebooks con sus salidas (nbviewer):** [1 · EDA y regresión logística](https://nbviewer.org/github/cristianatrio/pi-m4-churn-bancario-CristianAtrio/blob/main/Notebooks/1_EDA_RegresionLogistica.ipynb) · [2 · Gradient boosting y optimización](https://nbviewer.org/github/cristianatrio/pi-m4-churn-bancario-CristianAtrio/blob/main/Notebooks/2_GradientBoosting_Optimizacion.ipynb) · [3 · Segmentación no supervisada](https://nbviewer.org/github/cristianatrio/pi-m4-churn-bancario-CristianAtrio/blob/main/Notebooks/3_AprendizajeNoSupervisado.ipynb) · [4 · Umbral por costo de negocio](https://nbviewer.org/github/cristianatrio/pi-m4-churn-bancario-CristianAtrio/blob/main/Notebooks/4_Extra_credit.ipynb)

Proyecto Integrador del Módulo 4 de Data Science (Henry). Compara modelos de clasificación para anticipar
qué clientes van a abandonar un banco, segmenta la cartera con aprendizaje no supervisado y ajusta el umbral
de decisión según el costo de negocio.

## Caso de negocio

FinanceGuard (banco ficticio) pierde el **20.4%** de sus clientes por año y quiere bajar esa tasa al **15%**.
Captar un cliente nuevo cuesta bastante más que retener uno, así que el objetivo es darle al equipo de
retención una lista priorizada de clientes en riesgo antes de que se vayan.

Las clases están desbalanceadas (80/20): un modelo que diga "nadie se va" acierta el 80% y no sirve para nada.
Por eso las métricas principales son **ROC-AUC**, **PR-AUC** y **recall**, no el accuracy.

**Resultado:** CatBoost alcanza ROC-AUC 0.873 y PR-AUC 0.726 en test (contra 0.777 y 0.468 de la regresión
logística de base) y detecta el 77% de los clientes que se van. Si además se baja el umbral de decisión a 0.18
con una matriz de costos, la campaña de retención pasa de perder $2,100 a ganar $23,100 sobre el set de test.

## Resultados

Métricas sobre el set de test (20% de los datos, partición estratificada, `random_state=42`):

| Modelo | ROC-AUC | PR-AUC | F1 | Recall | Precision |
|---|---|---|---|---|---|
| **CatBoost** (elegido) | **0.8728** | **0.7262** | 0.6192 | **0.7690** | 0.5182 |
| Stacking (XGBoost + LightGBM + CatBoost) | 0.8705 | 0.7221 | 0.6282 | 0.5479 | 0.7360 |
| XGBoost optimizado (Grid Search) | 0.8690 | 0.7196 | 0.6071 | 0.7518 | 0.5092 |
| XGBoost (Optuna) | 0.8666 | 0.7152 | 0.6137 | 0.7592 | 0.5150 |
| Random Forest | 0.8645 | 0.7014 | 0.6223 | 0.6658 | 0.5841 |
| LightGBM | 0.8620 | 0.7067 | 0.6186 | 0.7174 | 0.5438 |
| XGBoost | 0.8581 | 0.7077 | 0.6113 | 0.7150 | 0.5339 |
| Regresión logística (baseline) | 0.7771 | 0.4680 | 0.4987 | 0.7002 | 0.3872 |

Se eligió CatBoost porque tiene el mejor ROC-AUC y PR-AUC y un recall alto. El Stacking tiene un F1 apenas
mayor, pero con el umbral por defecto detecta solo el 55% de los clientes que se van, y es más lento y más
difícil de explicar.

![Curvas ROC y Precision-Recall de todos los modelos](Documentacion/fig_roc_pr_comparacion.png)

### Umbral de decisión según el costo de negocio (extra credit)

Cada predicción tiene un costo distinto: un cliente en riesgo detectado y retenido vale **+$200**, una campaña
de retención innecesaria cuesta **-$50** y un cliente que se va sin ser detectado cuesta **-$500**. Con esa
matriz se probó el umbral de 0.10 a 0.90:

| Umbral | Recall | Precision | Beneficio en test |
|---|---|---|---|
| 0.50 (por defecto) | 0.757 | 0.520 | -$2,100 |
| **0.18 (óptimo)** | **0.958** | 0.296 | **+$23,100** |

Bajar el umbral genera más falsas alarmas, que son baratas, a cambio de perder muchos menos clientes, que son
caros. Limitación: el umbral se eligió sobre el mismo set de test para ilustrar el método; en producción
habría que elegirlo con validación cruzada o con un set de validación aparte.

![Beneficio según el umbral de decisión](Documentacion/fig_threshold_optimo.png)

### Hallazgos del análisis exploratorio

- **Edad:** es la variable más asociada al churn; la fuga se concentra entre los 40 y los 50 años.
- **Geografía:** Alemania tiene ~32% de churn, contra ~16% en Francia y España.
- **Cantidad de productos:** con 3 o 4 productos el churn supera el 80%.
- **Actividad:** los clientes no activos se van el doble que los activos.
- **Género:** las mujeres tienen una tasa de churn mayor que los hombres.
- No hay multicolinealidad entre las variables (VIF bajo).

### Segmentación de clientes

- **PCA:** las dos primeras componentes explican el 25.4% de la varianza y hacen falta 8 para llegar al 80%,
  así que los datos no se resumen bien en pocas dimensiones.
- **K-Means (K=4):** aísla un segmento de ~2,500 clientes (25%) con saldo alto (~$120k) y 1.5 productos en
  promedio, cuyo churn es del **32%**, el doble que el resto (~16%). Es el segmento a priorizar en las
  campañas de retención.
- **DBSCAN:** encuentra 53 grupos y marca un 16% de los clientes como atípicos. La cartera no tiene grupos
  densos bien separados, por eso K-Means resulta más útil para segmentar.

## Metodología

| Notebook | Contenido |
|---|---|
| [`1_EDA_RegresionLogistica`](Notebooks/1_EDA_RegresionLogistica.ipynb) | EDA, correlaciones y VIF, regresión logística con `class_weight='balanced'`, odds ratios con intervalos de confianza del 95%, validación cruzada estratificada (5 folds). |
| [`2_GradientBoosting_Optimizacion`](Notebooks/2_GradientBoosting_Optimizacion.ipynb) | Random Forest, XGBoost, LightGBM y CatBoost; importancia de variables; Grid Search sobre XGBoost (36 combinaciones × 5 folds); Optuna como alternativa opcional; Stacking con meta-learner de regresión logística. |
| [`3_AprendizajeNoSupervisado`](Notebooks/3_AprendizajeNoSupervisado.ipynb) | PCA, t-SNE, K-Means (codo + silhouette), DBSCAN (gráfico k-distance) y perfiles de negocio por segmento. |
| [`4_Extra_credit`](Notebooks/4_Extra_credit.ipynb) | Optimización del umbral de decisión de CatBoost con una matriz de costos. |

El informe completo, con todas las figuras y la discusión de cada modelo, está en
[`Documentacion/Reporte_Modelos.pdf`](Documentacion/Reporte_Modelos.pdf).

## Dataset

[`Churn_Modelling.csv`](Churn_Modelling.csv): 10,000 clientes y 14 columnas (perfil demográfico, saldo,
productos, actividad y la variable objetivo `Exited`). Es el dataset público *Bank Customer Churn*
de Kaggle. Antes de modelar se descartan `RowNumber`, `CustomerId` y `Surname`, que identifican al
cliente pero no aportan información predictiva.

## Estructura del repositorio

```
├── Churn_Modelling.csv          # dataset
├── baseline_metrics.json        # métricas de la regresión logística (generado por el notebook 1)
├── best_model_metrics.json      # métricas del mejor modelo (generado por el notebook 2)
├── requirements.txt
├── Notebooks/
│   ├── 1_EDA_RegresionLogistica.ipynb
│   ├── 2_GradientBoosting_Optimizacion.ipynb
│   ├── 3_AprendizajeNoSupervisado.ipynb
│   └── 4_Extra_credit.ipynb
└── Documentacion/
    ├── Reporte_Modelos.pdf      # informe final
    ├── comparacion_modelos.csv  # tabla comparativa de métricas
    └── fig_*.png                # figuras generadas por los notebooks
```

## Cómo ejecutarlo

Con Python 3.10:

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd Notebooks
jupyter notebook
```

Los notebooks usan rutas relativas (`../Churn_Modelling.csv`, `../Documentacion/`), así que hay que abrirlos
desde la carpeta `Notebooks/` y correrlos en orden: el 2 lee `baseline_metrics.json`, que genera el 1.
Todos los modelos usan `random_state=42` para que los resultados se puedan reproducir.

## Tecnologías

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · CatBoost · Optuna · SciPy · Matplotlib · Seaborn

## Autor

**Cristian Atrio** · Data Science, Henry
