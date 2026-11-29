# =============================================================================
# Parte 4 - Paso 3: predicciones fuera de pliegue, stacking, modelos finales,
# evaluación ÚNICA en test e interpretación (SHAP del XGBoost).
# Los hiperparámetros y los pesos del stacking se fijan solo con train (paso 2 y
# fuera de pliegue); el conjunto de prueba se usa una sola vez, al final.
# =============================================================================
source(here::here("R", "p4_funciones.R"))
library(parallel)

K  <- 10
A  <- readRDS(ruta_c("p4_ajuste.rds"))
d  <- cargar_datos()
y  <- d$train$rating
n  <- length(y)

# ---------------------------------------------------------------- 1. mejores configuraciones
mejor <- A$resumen |> group_by(familia) |> slice_min(rmse_cv, n = 1, with_ties = FALSE) |> ungroup()
cfg <- function(f) A$grids[[f]][mejor$cfg[mejor$familia == f], ]
extra <- function(f) mejor$extra[mejor$familia == f]
best <- list(enet = c(cfg("enet"), lambda = extra("enet")), rf = cfg("rf"),
             xgb = c(cfg("xgb"), rondas = extra("xgb")), svm = cfg("svm"), nnet = cfg("nnet"))
str(best)

# ---------------------------------------------------------------- 2. predicciones fuera de pliegue
oof <- matrix(NA_real_, n, 5, dimnames = list(NULL, c("enet", "rf", "xgb", "svm", "nnet")))
for (r in A$res) {
  if (r$cfg != mejor$cfg[mejor$familia == r$familia] || r$familia == "xgb") next
  i <- A$idx[[r$pliegue]]
  oof[i, r$familia] <- if (r$familia == "enet")
    r$salida[, which.min(abs(LAMBDAS - best$enet$lambda))] else r$salida
}
cl <- makeCluster(K)
invisible(clusterEvalQ(cl, { source(here::here("R", "p4_funciones.R")); NULL }))
clusterExport(cl, "best")
p_xgb <- parLapply(cl, seq_len(K), \(k) {
  F <- readRDS(ruta_c(sprintf("p4_pliegue_%02d.rds", k)))
  list(i = F$idx_va, p = pred_xgb(F$X_tr, F$y_tr, F$X_va, best$xgb, best$xgb$rondas, hilos = 1))
})
stopCluster(cl)
for (q in p_xgb) oof[q$i, "xgb"] <- q$p
stopifnot(!anyNA(oof))

pliegue_de <- integer(n); for (k in seq_len(K)) pliegue_de[A$idx[[k]]] <- k

# ---------------------------------------------------------------- 3. stacking (validado anidado)
# Pesos con los otros 9 pliegues, aplicados al pliegue que queda fuera
oof_stack <- numeric(n)
for (k in seq_len(K)) {
  fuera <- pliegue_de == k
  w <- pesos_stack(oof[!fuera, ], y[!fuera])
  oof_stack[fuera] <- oof[fuera, ] %*% w
}
pesos <- pesos_stack(oof, y)            # pesos finales (todo train)
oof_all <- cbind(oof, stack = oof_stack, promedio = rowMeans(oof))

base_cv_k <- map_dbl(seq_len(K), \(k) rmse(y[pliegue_de == k], mean(y[pliegue_de != k])))
cv_tabla <- map_dfr(colnames(oof_all), \(m) {
  r <- map_dbl(seq_len(K), \(k) rmse(y[pliegue_de == k], oof_all[pliegue_de == k, m]))
  tibble(modelo = m, rmse_cv = mean(r), se = sd(r) / sqrt(K),
         mejora_pct = 100 * (1 - mean(r) / mean(base_cv_k)))
}) |> arrange(rmse_cv)
rmse_pl <- sapply(colnames(oof_all), \(m)
  map_dbl(seq_len(K), \(k) rmse(y[pliegue_de == k], oof_all[pliegue_de == k, m])))
cat("\nLínea base CV:", round(mean(base_cv_k), 4), "\n"); print(cv_tabla)
cat("\nPesos del stacking:\n"); print(round(pesos, 3))
cat("\nCorrelación de las predicciones fuera de pliegue:\n"); print(round(cor(oof), 3))

# ---------------------------------------------------------------- 4. modelos finales (todo train)
F <- readRDS(ruta_c("p4_final.rds"))
stopifnot(identical(F$id_va, d$test$id))
set.seed(123)
m_xgb <- ajustar_xgb(F$X_tr, F$y_tr, best$xgb, best$xgb$rondas, hilos = 8)
pt <- cbind(
  enet = as.numeric(pred_enet(F$X_tr, F$y_tr, F$X_va, best$enet$alpha)[,
                      which.min(abs(LAMBDAS - best$enet$lambda))]),
  rf   = pred_rf(F$X_tr, F$y_tr, F$X_va, best$rf$mtry, best$rf$min_nodo, hilos = 8),
  xgb  = predict(m_xgb, xgb.DMatrix(F$X_va)),
  svm  = pred_svm(F$X_tr, F$y_tr, F$X_va, best$svm$cost, best$svm$gamma, best$svm$epsilon),
  nnet = pred_nnet(F$X_tr, F$y_tr, F$X_va, best$nnet$size, best$nnet$decay))
pt <- cbind(pt, stack = as.numeric(pt %*% pesos), promedio = rowMeans(pt))

# ---------------------------------------------------------------- 5. evaluación en test (una vez)
yte <- d$test$rating; nte <- length(yte)
p2 <- read_csv(ruta_p("gaming_2025_pred_test.csv"), show_col_types = FALSE)
p3 <- read_csv(ruta_p("gaming_2025_pred_test_p3.csv"), show_col_types = FALSE)
stopifnot(identical(p2$id, d$test$id), identical(p3$id, d$test$id))

P <- cbind(base = mean(y), p2_svm = p2$pred_svm, p3_ridge = p3$pred_ridge, pt)
etiq <- c(base = "Línea base", p2_svm = "SVM (parte 2)", p3_ridge = "Ridge (parte 3)",
          enet = "Elastic net (p4)", rf = "Random Forest (p4)", xgb = "XGBoost (p4)",
          svm = "SVM (p4)", nnet = "Red neuronal (p4)", stack = "Stacking (p4)",
          promedio = "Promedio simple (p4)")
E <- P - yte
rmse_b <- rmse(yte, P[, "base"])

set.seed(123); B <- 2000
ib <- matrix(sample.int(nte, nte * B, replace = TRUE), nrow = nte)
boot <- sapply(colnames(E), \(m) { e2 <- E[, m]^2; sqrt(colMeans(matrix(e2[ib], nrow = nte))) })

cortes <- quantile(y, c(1/3, 2/3))
clase  <- \(x) cut(x, c(-Inf, cortes, Inf), labels = c("Bajo", "Medio", "Alto"))
cl_obs <- clase(yte)

test_tabla <- tibble(modelo = colnames(P)) |>
  mutate(
    RMSE   = map_dbl(modelo, \(m) rmse(yte, P[, m])),
    ic_inf = map_dbl(modelo, \(m) quantile(boot[, m], .025)),
    ic_sup = map_dbl(modelo, \(m) quantile(boot[, m], .975)),
    MAE    = map_dbl(modelo, \(m) mean(abs(E[, m]))),
    R2_oos = 1 - (RMSE / rmse_b)^2,
    spearman = map_dbl(modelo, \(m) if (m == "base") NA else cor(yte, P[, m], method = "spearman")),
    sesgo  = map_dbl(modelo, \(m) mean(E[, m])),
    pendiente_calib = map_dbl(modelo, \(m) if (m == "base") NA else coef(lm(yte ~ P[, m]))[2]),
    exactitud = map_dbl(modelo, \(m) mean(clase(P[, m]) == cl_obs)),
    kappa  = map_dbl(modelo, \(m) if (m == "base") NA else
      confusionMatrix(clase(P[, m]), cl_obs)$overall["Kappa"]),
    sens_alto = map_dbl(modelo, \(m) mean(clase(P[, m])[cl_obs == "Alto"] == "Alto")),
    sens_bajo = map_dbl(modelo, \(m) mean(clase(P[, m])[cl_obs == "Bajo"] == "Bajo")),
    mejora_pct = 100 * (1 - RMSE / rmse_b),
    modelo = etiq[modelo])

pares <- list(c("stack", "p2_svm"), c("stack", "p3_ridge"), c("xgb", "p2_svm"),
              c("stack", "xgb"), c("stack", "rf"), c("stack", "promedio"),
              c("enet", "p3_ridge"), c("svm", "p2_svm"))
pares_tabla <- map_dfr(pares, \(p) {
  dlt <- boot[, p[1]] - boot[, p[2]]
  tibble(A = etiq[p[1]], B = etiq[p[2]], dif = rmse(yte, P[, p[1]]) - rmse(yte, P[, p[2]]),
         ic_inf = quantile(dlt, .025), ic_sup = quantile(dlt, .975), prob_A_mejor = mean(dlt < 0))
})

# Subgrupos
sub <- tibble(rating = yte,
  `Desarrollador no visto` = F$X_va[, "dev_nuevo"] == 1,
  `Editor no visto`        = F$X_va[, "pub_nuevo"] == 1,
  `Sin descripción`        = F$X_va[, "desc_faltante"] == 1,
  `Rating bajo (tercil)`   = cl_obs == "Bajo",
  `Rating alto (tercil)`   = cl_obs == "Alto",
  Todos = TRUE)
sub_tabla <- map_dfr(names(sub)[-1], \(g) {
  s <- sub[[g]]
  tibble(grupo = g, n = sum(s),
         base = rmse(yte[s], P[s, "base"]), p2_svm = rmse(yte[s], P[s, "p2_svm"]),
         stack = rmse(yte[s], P[s, "stack"]),
         sesgo_stack = mean(E[s, "stack"]), sesgo_p2_svm = mean(E[s, "p2_svm"]))
})

cat("\n================ TEST ================\n")
print(test_tabla |> mutate(across(where(is.numeric), \(x) round(x, 4))), width = 200)
print(pares_tabla |> mutate(across(where(is.numeric), \(x) round(x, 4))))
print(sub_tabla |> mutate(across(where(is.numeric), \(x) round(x, 4))))

# ---------------------------------------------------------------- 6. interpretación (SHAP)
shap <- predict(m_xgb, xgb.DMatrix(F$X_va), predcontrib = TRUE)
shap <- shap[, !colnames(shap) %in% c("BIAS", "(Intercept)"), drop = FALSE]  # xgboost 3 la llama "(Intercept)"
# xgboost puede sanear los nombres; las columnas vienen en el mismo orden que X
stopifnot(ncol(shap) == ncol(F$X_va))
colnames(shap) <- colnames(F$X_va)
shap_var <- tibble(variable = colnames(shap), shap_medio_abs = colMeans(abs(shap)),
                   grupo = grupo_de(colnames(shap))) |> arrange(desc(shap_medio_abs))
shap_grupo <- as_tibble(shap) |> mutate(fila = row_number()) |>
  pivot_longer(-fila, names_to = "variable", values_to = "s") |>
  mutate(grupo = grupo_de(variable)) |>
  group_by(grupo, fila) |> summarise(s = sum(s), .groups = "drop") |>
  group_by(grupo) |> summarise(shap_medio_abs = mean(abs(s)), .groups = "drop") |>
  arrange(desc(shap_medio_abs))
# Dirección: correlación entre el valor de la variable y su contribución
shap_var <- shap_var |> mutate(direccion = map_dbl(variable, \(v)
  suppressWarnings(cor(F$X_va[, v], shap[, v]))))
cat("\nSHAP por grupo:\n"); print(shap_grupo)
cat("\nSHAP, 20 variables principales:\n"); print(head(shap_var, 20))

# ---------------------------------------------------------------- 7. guardado
write_csv(cv_tabla,   ruta_p("p4_cv_modelos.csv"))
write_csv(as_tibble(rmse_pl) |> mutate(pliegue = seq_len(K), .before = 1), ruta_p("p4_cv_por_pliegue.csv"))
write_csv(enframe(pesos, "modelo", "peso"), ruta_p("p4_pesos_stack.csv"))
write_csv(test_tabla, ruta_p("p4_resultados_test.csv"))
write_csv(pares_tabla, ruta_p("p4_comparaciones_test.csv"))
write_csv(sub_tabla,  ruta_p("p4_subgrupos_test.csv"))
write_csv(shap_var,   ruta_p("p4_shap_variables.csv"))
write_csv(shap_grupo, ruta_p("p4_shap_grupos.csv"))
write_csv(as_tibble(pt) |> mutate(id = d$test$id, rating = yte, .before = 1), ruta_p("p4_pred_test.csv"))
write_csv(as_tibble(oof_all) |> mutate(id = d$train$id, rating = y, pliegue = pliegue_de, .before = 1),
          ruta_p("p4_pred_oof_train.csv"))
saveRDS(best, ruta_p("p4_hiperparametros.rds"))
xgb.save(m_xgb, ruta_c("p4_xgb_final.json"))
cat("\nFIN\n")
