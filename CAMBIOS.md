# Cambios al proyecto (noviembre de 2026)

Este documento resume lo que se cambió en el proyecto y por qué, para que puedas revisarlo antes de seguir trabajando.

**En corto:**

- Se agregó una **Parte 4** con modelos nuevos. Reduce el error de prueba de **0.319** (tu SVM de la parte 2) a **0.306**.
- Se corrigieron inconsistencias en los reportes de las partes 1, 2 y 3.
- **Ninguno de tus archivos de datos ni de tus scripts de las partes 1 a 3 cambió de resultado.** Solo cambiaron los textos de los reportes `.qmd` y se agregaron archivos nuevos de la parte 4.

---

## 1. Qué hay que saber antes de nada

1. **Las partes 1 y 2 necesitan el paquete `funModeling` para renderizar.** Ese paquete no estaba instalado en la máquina donde se hicieron los cambios, así que `ProyectoML.html` y `V2.html` **no se volvieron a generar**: todavía muestran la versión anterior del texto. Vuelve a renderizar `ProyectoML.qmd` y `V2.qmd` para que los HTML reflejen las correcciones. `V3.html` y `V4.html` sí están actualizados.
2. **Cambió la recomendación de la parte 1.** El texto recomendaba el árbol de regresión, pero con los resultados que produce el código actual, el árbol tiene el RMSE más alto de los cuatro. Ahora se recomienda la regresión múltiple (sección 3).
3. **Revisa si el curso permite estos modelos en la parte 4.** En la parte 3 escribiste que los ensambles, los *stacks* y el elastic net quedaban fuera "por restricción del proyecto". La parte 4 sí los usa. Si el 
4. **El autor de `V4.qmd` aparece como tú**, igual que en las otras partes. Cámbialo si debe figurar otra persona.

---

## 2. Parte 4 (nueva): `Reporte/V4.qmd` y `R/p4_*.R`

### Por qué

Las partes 1 a 3 llegaron a un techo: modelos muy distintos daban casi el mismo error, y en la parte 3 regularizar o cambiar el GLM no movió nada. Cuando eso pasa, el límite está en la información que reciben los modelos y en su forma, no en el ajuste fino. Hubo tres diagnósticos:

1. **Desarrolladores y editores perdían su información.** Con el umbral de 30 juegos, la mayoría de los estudios quedaban todos juntos en "otro", y la identidad del estudio es justamente la mejor pista del rating.
2. **El texto de la descripción no se usaba.**
3. **No había ensambles.** Solo había un árbol, que es inestable.

También había un **problema de fuga** en `exper_pub` y `exper_dev`. En entrenamiento contaban al propio juego y en prueba no, así que en entrenamiento un editor nunca tenía experiencia 0 y en prueba sí. Tú mismo lo detectaste en la parte 2 (la hoja del árbol que pasó de 3.6 % a 8.0 %).

### Qué se hizo

- **Mismo split, misma semilla y mismos 10 pliegues** que en las partes 2 y 3, para comparar sobre los mismos juegos.
- **Variables nuevas, construidas dentro de cada pliegue**, para que la validación cruzada no vea información del pliegue de validación:
  - **Codificación por objetivo suavizada** de desarrolladores, editores, plataformas y géneros: `te_dev`, `te_pub`, `te_plat` y `te_gen`. Se calcula como (n · media + 20 · media global) / (n + 20), así que un estudio con pocos juegos recibe casi la media global.
  - **Puntaje de texto** (`texto`): un ridge sobre TF-IDF de la descripción y el nombre.
  - **`exper_*` corregida** (sin contar el propio juego), más los indicadores `dev_nuevo` y `pub_nuevo`.
  - Las variables que usan el `rating` se calculan **fuera de pliegue**, con una validación interna de 5 partes. Así ningún juego recibe una variable calculada con su propio rating.
- **Cinco familias de modelos**, con hiperparámetros elegidos por validación cruzada de 10 pliegues: elastic net, Random Forest, XGBoost, SVM radial y red neuronal. A eso se suma un **stacking** que combina los cinco con pesos no negativos que suman 1, validado de forma anidada.
- **El conjunto de prueba se usó una sola vez**, al final, comparando contra las predicciones guardadas de tus partes 2 y 3, con bootstrap pareado.

### Resultados en prueba (1,792 juegos)

| Modelo | RMSE | R² fuera de muestra | Mejora vs. línea base |
|---|---|---|---|
| Línea base (media) | 0.3439 | 0 | — |
| Ridge (parte 3) | 0.3273 | 0.094 | 4.8 % |
| SVM (parte 2) | 0.3193 | 0.138 | 7.2 % |
| Elastic net (p4) | 0.3162 | 0.154 | 8.1 % |
| SVM (p4) | 0.3135 | 0.169 | 8.9 % |
| Random Forest (p4) | 0.3077 | 0.199 | 10.5 % |
| **XGBoost (p4)** | **0.3069** | **0.203** | **10.7 %** |
| **Stacking (p4)** | **0.3061** | **0.207** | **11.0 %** |

- **La mejora frente a tu SVM es real.** El stacking baja el error 0.013, con un IC 95 % de [−0.018, −0.009] que no toca el cero.
- **Una parte de la mejora viene de las variables.** El mismo SVM baja de 0.319 a 0.314 solo con las variables nuevas. El resto viene de los ensambles de árboles.
- **Las variables más importantes** según SHAP son `te_dev`, `te_pub` y `texto`, justo la información que antes se perdía.
- **Se recomienda XGBoost.** Empata con el stacking (la diferencia de 0.0008 es ruido), es más simple y está mejor calibrado: su pendiente de calibración es 1.01, frente a 1.16 del stacking. También clasifica mejor en terciles (exactitud 0.463).
- **Limitación:** todos los modelos siguen comprimiendo las predicciones hacia la media, y los juegos con un estudio sin historial siguen siendo los más difíciles.

### Archivos nuevos

| Archivo | Qué es |
|---|---|
| `R/p4_funciones.R` | Funciones comunes: carga de datos, split, construcción de variables y modelos |
| `R/p4_01_caracteristicas.R` | Construye las variables de los 10 pliegues y las de train → test (≈ 1 min) |
| `R/p4_02_ajuste.R` | Ajuste de hiperparámetros en paralelo (**≈ 6 horas** con 16 núcleos) |
| `R/p4_03_final.R` | Stacking, modelos finales, evaluación en prueba y SHAP (≈ 5 min) |
| `Reporte/V4.qmd` y `V4.html` | Reporte de la parte 4. Lee los resultados guardados, no reentrena, y renderiza en segundos |
| `Data/Processed/p4_*.csv` y `p4_hiperparametros.rds` | Resultados de la parte 4 |

Los scripts se ejecutan en orden desde la carpeta `ProyectoML`. La carpeta `Data/Cache/` (variables por pliegue y modelo XGBoost) se regenera con los scripts, así que se agregó a `.gitignore`. Sin ella, `V4.qmd` igual renderiza; solo omite las gráficas de dependencia SHAP y muestra un aviso.

Paquetes que usa: `tidyverse`, `caret`, `glmnet`, `ranger`, `xgboost` (versión 3.x), `e1071`, `nnet`, `tidytext`, `quadprog` y `here`.

---

## 3. Correcciones a la parte 1 (`Reporte/ProyectoML.qmd`)

**Problema:** la prosa de la evaluación se había escrito con una versión anterior de los datos y no coincidía con lo que calcula el código. Por ejemplo:

| El texto decía | El código da |
|---|---|
| 1,793 juegos de prueba | 1,792 |
| Línea base 0.3407 (y 0.3406 en otras partes) | 0.3439 |
| Árbol con 12 hojas | 14 hojas |
| La clase más frecuente es Alto | Es Bajo |
| Cortes en 3.80 y 4.08 | 3.80 y 4.09 |
| Árbol con el menor RMSE (≈ 0.3255) | El árbol tiene el mayor (0.3294); la regresión y el kNN, el menor (0.3285) |

También estaban desactualizadas las matrices de confusión, las métricas por clase y la tabla final.

**Qué se cambió:**

- **Los números del texto de la evaluación ahora se calculan en línea** (`` `r ...` ``), y las tablas de métricas se generan desde los objetos (`cm_lm`, `cm_knn`, etc.) con funciones auxiliares del bloque `aux-texto`. Así el texto no puede volver a desincronizarse del código.
- **La interpretación del árbol se reescribió** con el árbol actual: 14 hojas, cortes en `genres`, `anio`, `publishers` y `platforms`.
- **Se reemplazaron las notas "Pendiente: añadir RMSE, MAE y R²..."** por las métricas de regresión de cada modelo.
- **Conclusión 3:** se recomienda la **regresión múltiple**, porque empata con el menor RMSE, es la más simple y se interpreta. El árbol queda como alternativa si interesa clasificar en terciles, donde sí es el mejor.
- **Dependencia circular:** la parte 1 leía archivos que genera la parte 2 (`gaming_2025_fe_train.csv`, `gaming_2025_pred_test.csv`), así que en una copia limpia no se podía ejecutar primero. Esas verificaciones ahora solo se hacen si los archivos existen.

---

## 4. Correcciones a la parte 2 (`Reporte/V2.qmd`)

- **Texto pegado de un asistente.** Había una sección que empezaba con "Este texto sustituye a las discusiones genéricas... Todas las cifras salen de tu `V2_1.html`". Se hizo lo que esa nota indicaba: cada discusión se movió a su subsección de la evaluación, reemplazando la discusión genérica, y la nota se eliminó. La tabla de resultados de test quedó al inicio de "Error de predicción en test". Se comprobaron varias cifras de ese texto contra la salida y coinciden.
- **Espacios `___` sin llenar (17).** En las hipótesis del modelado había valores por completar. Se llenaron con expresiones en línea: RMSE fuera de pliegue, `razon_sd`, `k`, número de hojas, rangos de predicción, porcentaje sobre el umbral de apalancamiento y `gamma`.
- **Conclusión 3 con valores intercambiados.** Decía que la regresión, el kNN y el árbol tenían 0.3244, 0.3259 y 0.3265. Los valores correctos son regresión 0.3259, kNN 0.3244 y árbol 0.3265.
- **"Conclusiones preliminares"** pasó a llamarse "Conclusiones de la validación (escritas antes de ver el error de test)". La frase "El RMSE de test se completa al ejecutar..." se reemplazó porque el test ya está calculado.
- Se quitó el "(completar con lo que se obtenga)" de un encabezado.

---

## 5. Correcciones a la parte 3 (`Reporte/V3.qmd`)

- **Dos caracteres `<` sueltos** entre bloques de código.
- **La nota sobre la parte 2** decía que su tabla de validación tenía intercambiados la regresión y el kNN. La tabla está bien; el error estaba en la conclusión 3 de la parte 2, ya corregida. Se actualizó la nota.
- **Faltaban la discusión y las conclusiones del test.** Se agregaron:
  - una tabla que contrasta las expectativas que fijaste antes del test con el resultado (todas se cumplieron);
  - la lectura de los resultados;
  - seis conclusiones.

  La idea central es que regularizar o cambiar el enlace del GLM no mueve el error (0.3273 a 0.3279). Además, el ridge y el lasso clasifican peor en terciles porque contraen más las predicciones.

`V3.html` se volvió a renderizar sin errores. Sus archivos de salida (`gaming_2025_pred_test_p3.csv`, `resultados_test_p3.csv` y los `.rds` de la parte 3) se regeneraron con diferencias solo de redondeo (≈ 10⁻¹⁵).

---

## 6. Cómo se verificó

- **Parte 1:** como no se pudo renderizar por `funModeling`, se ejecutó todo su código desde el split y se evaluó cada expresión en línea, sin errores. Se revisó el texto resultante contra las salidas.
- **Parte 2:** no se pudo ejecutar. Se comprobó que las 27 expresiones en línea usan objetos definidos antes del punto donde aparecen. **Es la parte que más conviene revisar al renderizar.**
- **Partes 3 y 4:** renderizadas completas.
- **Datos:** se compararon las sumas de verificación de `Data/Processed` antes y después. Los archivos de las partes 1 y 2 quedaron idénticos.

---

## 7. Pendientes y sugerencias

- **Renderizar `ProyectoML.qmd` y `V2.qmd`** con `funModeling` instalado. Si `install.packages("funModeling")` no lo encuentra, se puede instalar desde el archivo de CRAN.
- **El conjunto de prueba se ha usado en las cuatro partes.** Cada parte lo usa una sola vez, pero al comparar entre partes la estimación del mejor modelo es un poco optimista. En la parte 4 la validación cruzada (0.3056) coincide con la prueba (0.3061), lo que indica que el efecto es pequeño.
- **La parte 2 menciona una "segunda parte de la evaluación"** (reajustar los modelos de la parte 1 con `train2`) que no está hecha.
- **El `README.md` no menciona la parte 4.**

Los fundamentos de cada decisión están en las notas del curso: *Playbook de proyecto de ciencia de datos*, *Ingeniería de características*, *Remuestreo*, *Ajuste de hiperparámetros*, *Regresión penalizada*, *Random Forest*, *Boosting y XGBoost*, *Stacking*, *Métodos de conjunto*, *Minería de texto en R* e *Importancia de variables e interpretabilidad*. Donde el reporte usa criterio propio y no de las notas (por ejemplo, el suavizado m = 20 o no ampliar grillas cuya superficie es plana), lo dice explícitamente.
