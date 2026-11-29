# =============================================================================
# Parte 4 - Paso 2: ajuste de hiperparámetros con los 10 pliegues (solo train)
# Familias: elastic net (incluye ridge y lasso), Random Forest, XGBoost, SVM y red
# neuronal. Cada combinación se evalúa en los 10 pliegues con las variables
# construidas DENTRO de cada pliegue (paso 1).
# Salida: Data/Cache/p4_ajuste.rds y Data/Processed/p4_ajuste_resumen.csv
# =============================================================================
source(here::here("R", "p4_funciones.R"))
library(parallel)

K <- 10
set.seed(2024)
grid_xgb <- tibble(
  eta = 0.03,
  max_depth        = sample(c(2, 3, 4, 5, 6), 30, TRUE),
  min_child_weight = sample(c(1, 5, 10, 20, 40), 30, TRUE),
  subsample        = sample(c(0.6, 0.8, 1), 30, TRUE),
  colsample_bytree = sample(c(0.3, 0.5, 0.7), 30, TRUE),
  lambda           = sample(c(1, 5, 20), 30, TRUE)) |> distinct()
RONDAS <- 2000

grids <- list(
  enet = tibble(alpha = c(0, 0.1, 0.25, 0.5, 0.75, 1)),
  rf   = expand_grid(mtry = c(5, 10, 20, 35, 50, 75), min_nodo = c(3, 10, 25)),
  xgb  = grid_xgb,
  svm  = expand_grid(cost = c(0.5, 1, 2, 4), gamma = c(0.001, 0.002, 0.005, 0.01), epsilon = 0.1),
  nnet = expand_grid(size = c(3, 5, 10), decay = c(0.5, 1, 2)))
grids <- map(grids, \(g) mutate(g, cfg = row_number(), .before = 1))

# Orden: primero los trabajos más largos (mejor reparto entre procesos)
trabajos <- map_dfr(c("xgb", "svm", "nnet", "rf", "enet"), \(f)
  expand_grid(familia = f, cfg = grids[[f]]$cfg, pliegue = seq_len(K)))
trabajos <- split(trabajos, seq_len(nrow(trabajos)))

ejecutar <- function(tb) {
  if (!exists(".F") || .k != tb$pliegue) {
    .F <<- readRDS(ruta_c(sprintf("p4_pliegue_%02d.rds", tb$pliegue))); .k <<- tb$pliegue
  }
  F <- .F; g <- grids[[tb$familia]][tb$cfg, ]
  out <- switch(tb$familia,
    enet = pred_enet(F$X_tr, F$y_tr, F$X_va, g$alpha),
    rf   = pred_rf(F$X_tr, F$y_tr, F$X_va, g$mtry, g$min_nodo),
    xgb  = curva_xgb(F$X_tr, F$y_tr, F$X_va, F$y_va, g, RONDAS),
    svm  = pred_svm(F$X_tr, F$y_tr, F$X_va, g$cost, g$gamma, g$epsilon),
    nnet = pred_nnet(F$X_tr, F$y_tr, F$X_va, g$size, g$decay))
  c(as.list(tb), list(salida = out))
}

cl <- makeCluster(detectCores() - 2)
invisible(clusterEvalQ(cl, { source(here::here("R", "p4_funciones.R")); NULL }))
clusterExport(cl, c("grids", "RONDAS"))
t0 <- Sys.time()
res <- parLapplyLB(cl, trabajos, ejecutar)
stopCluster(cl)
cat("Ajuste terminado en", round(difftime(Sys.time(), t0, units = "mins"), 1), "min\n")

# ---------------------------------------------------------------- resumen
y_va <- map(seq_len(K), \(k) readRDS(ruta_c(sprintf("p4_pliegue_%02d.rds", k)))$y_va)
idx  <- map(seq_len(K), \(k) readRDS(ruta_c(sprintf("p4_pliegue_%02d.rds", k)))$idx_va)

resumen <- map_dfr(res, \(r) {
  y <- y_va[[r$pliegue]]
  if (r$familia == "enet") {
    tibble(familia = "enet", cfg = r$cfg, pliegue = r$pliegue, extra = LAMBDAS,
           rmse = apply(r$salida, 2, \(p) rmse(y, p)))
  } else if (r$familia == "xgb") {
    tibble(familia = "xgb", cfg = r$cfg, pliegue = r$pliegue, extra = seq_along(r$salida),
           rmse = r$salida)
  } else {
    tibble(familia = r$familia, cfg = r$cfg, pliegue = r$pliegue, extra = NA_real_,
           rmse = rmse(y, r$salida))
  }
}) |>
  group_by(familia, cfg, extra) |>
  summarise(rmse_cv = mean(rmse), se = sd(rmse) / sqrt(n()), n = n(), .groups = "drop")

# En xgb, `extra` es el número de árboles; solo cada 50 para no inflar la tabla
resumen <- resumen |> filter(familia != "xgb" | extra %% 50 == 0)

saveRDS(list(res = res, grids = grids, resumen = resumen, idx = idx), ruta_c("p4_ajuste.rds"))
write_csv(resumen, ruta_p("p4_ajuste_resumen.csv"))

mejores <- resumen |> group_by(familia) |> slice_min(rmse_cv, n = 1, with_ties = FALSE) |>
  ungroup() |> arrange(rmse_cv)
print(mejores)
walk(names(grids), \(f) {
  m <- mejores |> filter(familia == f)
  cat("\n", f, ": "); print(as.data.frame(grids[[f]][m$cfg, ]))
})
