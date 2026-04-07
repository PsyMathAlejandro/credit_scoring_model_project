# Motor de Credit Scoring y Valoración de Pérdida Esperada
### Diplomado en Ciencia de Datos — ENES UNAM León, Guanajuato

---

## Descripción

Este proyecto construye un motor de riesgo de crédito basado en Machine Learning para estimar la pérdida económica esperada de una cartera de créditos al consumo originada por la plataforma Lending Club.

El motor implementa la fórmula estándar de riesgo de crédito definida por el marco regulatorio de **Basilea II**:

$$EL = PD \times LGD \times EAD$$

| Componente | Descripción | Técnica |
|------------|-------------|---------|
| **PD** — Probability of Default | Probabilidad de impago | Clasificación binaria |
| **LGD** — Loss Given Default | Porcentaje del capital perdido dado el impago | Regresión |
| **EAD** — Exposure at Default | Monto financiado (`funded_amnt`) | Variable directa |

---

## Resultados

| Concepto | Valor |
|----------|-------|
| Créditos evaluados | 2,139,643 |
| Inversión total (X) | $573,430,803,479 MXN |
| Pérdida esperada (Y) | $26,631,837,432 MXN |
| Tasa de pérdida | 4.64% |
| Retorno neto esperado | 8.70% anual |
| AUC-ROC (modelo PD) | 0.7594 |
| R² (modelo LGD) | 0.4681 |

---

## Estructura del Proyecto

```
credit-scoring/
│
└── motor_credit_scoring_explicado.ipynb   # Notebook principal
```

---

## Pipeline

```
Fase 0 — Preprocesamiento
   ├── Análisis exploratorio (EDA)
   ├── Tratamiento de nulos (flag + mediana + moda)
   ├── Detección y corrección de data leakage
   ├── Encoding (ordinal, one-hot, cíclico)
   └── Normalización y split estratificado 80/20

Fase 1 — Probability of Default (PD)
   ├── Baseline: Regresión Logística  → AUC: 0.7363
   ├── XGBoost Classifier             → AUC: 0.7594 ✓
   ├── Red Neuronal Densa             → AUC: 0.7594
   └── Calibración Platt Scaling      → PD promedio: 0.1308 ≈ tasa real 0.1307

Fase 2 — Loss Given Default (LGD)
   ├── Cálculo: Loss = 100 × max_bal_owed / funded_amnt
   ├── Detección de proxies matemáticos (leakage indirecto)
   └── XGBoost Regressor → MAE: 39%, R²: 0.4681

Fase 3 — Expected Loss
   ├── EL = PD × LGD × EAD por crédito
   ├── Agregación a nivel cartera en MXN
   ├── Segmentación por grade
   ├── Análisis de rentabilidad neta
   └── Proyección de payback period
```

---

## Hallazgos Clave

**1. Data Leakage detectado en dos iteraciones**

Durante el entrenamiento del modelo PD se detectó que columnas post-originación inflaban el AUC a 0.98:

| Variable | Problema |
|----------|----------|
| `princ_rec` | Capital recuperado — solo existe después del default |
| `remaining_princ_for_tot_amnt_fund` | Capital pendiente final — información post-originación |
| `paym_rec_for_tot_amnt_fund` | Pagos totales recibidos — información post-originación |
| `monthly_payment` | Proxy matemático de `funded_amnt` en el modelo LGD |

Al eliminarlas, el AUC descendió a 0.7594 — valor coherente con el rango de la industria (0.75-0.85).

**2. Calibración de probabilidades necesaria**

`scale_pos_weight=6.65` inflaba la PD promedio de 0.13 a 0.42, triplicando la pérdida estimada. Se aplicó Platt Scaling para corregirlo.

**3. Red Neuronal ≈ XGBoost en datos tabulares**

Ambos modelos produjeron AUC prácticamente idéntico (0.7594 vs 0.7594), confirmando que la complejidad adicional de las redes neuronales no garantiza mejor rendimiento en datos tabulares estructurados.

**4. Grades F y G son los más rentables**

A pesar de tener las tasas de pérdida más altas (~9.5%), sus tasas de interés (25-28%) generan el mayor retorno neto, superando ampliamente la pérdida esperada.

---

## Rentabilidad por Grade

| Grade | Créditos | Tasa interés | Tasa pérdida | Retorno neto | Recomendación |
|-------|----------|-------------|-------------|-------------|---------------|
| A | 410,590 | 7.09% | 1.46% | 5.62% | ✓ Comprar |
| B | 629,920 | 10.67% | 3.25% | 7.42% | ✓ Comprar |
| C | 613,212 | 14.12% | 5.29% | 8.84% | ✓ Comprar |
| D | 305,461 | 18.08% | 7.10% | 10.98% | ⚠ Evaluar |
| E | 129,073 | 21.68% | 8.54% | 13.14% | ⚠ Evaluar |
| F | 39,933 | 25.28% | 9.50% | 15.78% | ⚠ Evaluar |
| G | 11,454 | 27.91% | 9.71% | 18.20% | ⚠ Evaluar |

---

## Dataset

**Fuente:** [Lending Club Loan Data — Kaggle](https://www.kaggle.com/datasets/db0boy/lending-club-loan-data-cleared/data)

| Característica | Valor |
|---------------|-------|
| Registros | 2,139,643 |
| Variables | 45 |
| Periodo | 2012 — 2018 |
| Target | `default` (0 = pagó, 1 = incumplió) |
| Tasa de default | 13.07% |

---

## Tecnologías

| Librería | Uso |
|----------|-----|
| `pandas`, `numpy` | Manipulación de datos |
| `scikit-learn` | Preprocesamiento, Regresión Logística, métricas |
| `xgboost` | Modelos PD y LGD |
| `tensorflow / keras` | Red Neuronal |
| `matplotlib` | Visualizaciones |
| `joblib` | Persistencia de modelos |

**Entorno:** Google Colab T4 GPU — Python 3.10

---

## Instalación

```bash
# Clonar el repositorio
git clone https://github.com/PsyMathAlejandro/credit_scoring_model_project.git
cd credit-scoring

# Instalar dependencias
pip install pandas numpy scikit-learn xgboost tensorflow-cpu matplotlib 

# Abrir el notebook
jupyter notebook motor_credit_scoring_explicado.ipynb
```

---

## Limitaciones

- **AUC-ROC = 0.7594:** el modelo discrimina correctamente en el 75.92% de los casos — existe un 24.06% de incertidumbre en las predicciones individuales.
- **R² = 0.4681 (LGD):** el modelo explica el 46.81% de la variación en la severidad de pérdida, consistente con la literatura académica para este tipo de modelos.
- **Datos históricos (2012-2018):** cambios en el perfil de solicitantes o condiciones macroeconómicas pueden reducir la validez predictiva (*model drift*).
- **Tipo de cambio fijo:** las cifras en MXN asumen un tipo de cambio de $1915 USD/MXN — actualizar según el valor vigente al momento del análisis.

---

## Referencias

1. Basel Committee on Banking Supervision. (2005). *An Explanatory Note on the Basel II IRB Risk Weight Functions*. BIS.
2. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*.
3. Loterman et al. (2012). Benchmarking Regression Algorithms for Loss Given Default Modeling. *International Journal of Forecasting*.
4. Platt, J. (1999). Probabilistic Outputs for Support Vector Machines. *Advances in Large Margin Classifiers*.

---

## Autor

Gabriel Alejandro Herrera Gandarela

Desarrollado como proyecto final del **Diplomado en Ciencia de Datos**  
ENES UNAM León, Guanajuato

> Este proyecto fue desarrollado originalmente como entregable de un curso de
> Ciencia de Datos y extendido para el Diplomado con análisis de rentabilidad,
> calibración de probabilidades, detección de data leakage y proyección de
> payback period.

---

*Código desarrollado con fines académicos y de portafolio profesional.*
