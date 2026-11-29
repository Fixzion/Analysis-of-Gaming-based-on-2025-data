# =============================================================================
# Parte 4 - Paso 1: variables por pliegue (10) y variables finales (train -> test)
# Ejecutar desde la carpeta del proyecto:  Rscript R/p4_01_caracteristicas.R
# Salida: Data/Cache/p4_pliegue_<k>.rds y Data/Cache/p4_final.rds (no van a git)
# =============================================================================
source(here::here("R", "p4_funciones.R"))
library(parallel)

d   <- cargar_datos()
tok <- tokenizar(d$datos)
dir.create(ruta_c(), showWarnings = FALSE, recursive = TRUE)

trabajos <- c(as.list(seq_along(d$f_in)), list("final"))
cl <- makeCluster(min(length(trabajos), detectCores() - 2))
clusterEvalQ(cl, source(here::here("R", "p4_funciones.R")))
clusterExport(cl, c("d", "tok"))

t0 <- Sys.time()
invisible(parLapply(cl, trabajos, \(k) {
  if (identical(k, "final")) {
    F <- construir(d$train, d$test, tok, semilla = 999)
    saveRDS(F, ruta_c("p4_final.rds"))
  } else {
    F <- construir(d$train[d$f_in[[k]], ], d$train[d$f_out[[k]], ], tok, semilla = k)
    F$idx_va <- d$f_out[[k]]
    saveRDS(F, ruta_c(sprintf("p4_pliegue_%02d.rds", k)))
  }
  NULL
}))
stopCluster(cl)
cat("Variables construidas en", round(difftime(Sys.time(), t0, units = "mins"), 1), "min\n")

F <- readRDS(ruta_c("p4_final.rds"))
cat("Final: train", dim(F$X_tr), "| test", dim(F$X_va), "| NA:", sum(is.na(F$X_tr)), sum(is.na(F$X_va)), "\n")
print(table(grupo_de(colnames(F$X_tr))))
