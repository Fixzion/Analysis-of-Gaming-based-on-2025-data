# =============================================================================
# Parte 4 - Funciones comunes: datos, split, pliegues, variables y modelos
# -----------------------------------------------------------------------------
# Todo lo que aprende de los datos (vocabularios, medianas, frecuencias,
# codificaciones por objetivo y el modelo de texto) se calcula SOLO con el
# conjunto de entrenamiento que recibe `construir()`. Las variables que usan
# `rating` se calculan para las filas de entrenamiento con validación cruzada
# interna (fuera de pliegue), para que el modelo nunca vea el rating del propio
# juego a través de ellas.
# =============================================================================
suppressPackageStartupMessages({
  library(tidyverse); library(caret); library(glmnet); library(ranger)
  library(xgboost); library(e1071); library(nnet); library(tidytext)
  library(Matrix); library(here)
})

ruta_p <- function(...) here("Data", "Processed", ...)
ruta_c <- function(...) here("Data", "Cache", ...)
rmse   <- function(o, p) sqrt(mean((o - p)^2))

# -----------------------------------------------------------------------------
# Datos y split (el mismo de las partes 2 y 3)
# -----------------------------------------------------------------------------
cargar_datos <- function() {
  etl  <- read_csv(ruta_p("gaming_2025_etl.csv"), show_col_types = FALSE)
  limp <- read_csv(ruta_p("gaming_2025_limpio.csv"), show_col_types = FALSE) |>
    select(id, name, description, released)
  stopifnot(identical(etl$id, limp$id))
  datos <- left_join(etl, limp, by = "id")

  set.seed(123)
  idx <- createDataPartition(datos$rating, p = 0.8, list = FALSE)[, 1]
  train <- datos[idx, ]
  test  <- datos[-idx, ]

  # Verificación contra los archivos de la parte 2
  ids_tr <- read_csv(ruta_p("gaming_2025_fe_train.csv"), col_select = id, show_col_types = FALSE)$id
  ids_te <- read_csv(ruta_p("gaming_2025_fe_test.csv"),  col_select = id, show_col_types = FALSE)$id
  stopifnot(identical(train$id, ids_tr), identical(test$id, ids_te))

  # Los mismos 10 pliegues de las partes 2 y 3
  set.seed(123)
  f_in  <- createFolds(train$rating, k = 10, list = TRUE, returnTrain = TRUE)
  f_out <- lapply(f_in, \(i) setdiff(seq_len(nrow(train)), i))

  list(datos = datos, train = train, test = test, f_in = f_in, f_out = f_out)
}

# -----------------------------------------------------------------------------
# Tokens de texto (descripción y nombre). Tokenizar no aprende nada de los datos.
# -----------------------------------------------------------------------------
tokenizar <- function(datos) {
  patron <- "^[a-z][a-z']+$"
  desc <- datos |> filter(!is.na(description)) |> select(id, texto = description) |>
    unnest_tokens(word, texto) |>
    filter(!word %in% stop_words$word, str_detect(word, patron))
  nom <- datos |> select(id, texto = name) |>
    unnest_tokens(word, texto) |>
    filter(!word %in% stop_words$word, str_detect(word, patron)) |>
    mutate(word = paste0("nm_", word))
  bind_rows(desc, nom) |> count(id, word)
}

# -----------------------------------------------------------------------------
# Auxiliares de variables
# -----------------------------------------------------------------------------
lista <- function(x) lapply(str_split(x, ", "), \(v) v[!is.na(v) & v != ""])
tabla <- function(l) { t <- table(unlist(l)); setNames(as.numeric(t), names(t)) }

multi_hot <- function(l, vocab, pref) {
  m <- matrix(0L, length(l), length(vocab))
  otro <- integer(length(l))
  for (i in seq_along(l)) {
    j <- match(l[[i]], vocab)
    m[i, j[!is.na(j)]] <- 1L
    otro[i] <- as.integer(any(is.na(j)))
  }
  colnames(m) <- paste0(pref, "_", make.names(vocab))
  cbind(m, `colnames<-`(matrix(otro), paste0(pref, "_otro")))
}

# Experiencia: log1p del mayor número de juegos del editor/desarrollador en train.
# En las filas de entrenamiento se descuenta el propio juego (corrige la asimetría
# detectada en la parte 2: en test un editor nuevo vale 0; en train nunca valía 0).
experiencia <- function(l, tab, es_train) {
  vapply(seq_along(l), \(i) {
    f <- tab[l[[i]]]; f[is.na(f)] <- 0
    if (es_train) f <- f - 1
    if (length(f) == 0) 0 else log1p(max(f))
  }, numeric(1))
}

# Codificación por objetivo suavizada: (n * media + m * media_global) / (n + m).
# Un juego con varios valores recibe el promedio de las codificaciones de sus valores;
# si ninguno se vio en entrenamiento, recibe la media global.
te_ajustar <- function(l, y, m = 20) {
  d <- tibble(v = unlist(l), y = rep(y, lengths(l))) |>
    group_by(v) |> summarise(n = n(), s = sum(y), .groups = "drop")
  g <- mean(y)
  c(setNames((d$s + m * g) / (d$n + m), d$v), .global = g)
}
te_aplicar <- function(l, enc) {
  vapply(l, \(v) { e <- enc[v]; e <- e[!is.na(e)]
    if (length(e)) mean(e) else enc[[".global"]] }, numeric(1))
}

# Puntuación de texto: ridge sobre TF-IDF (log(1 + tf) * idf), vocabulario e idf de train
texto_puntuar <- function(tok, ids_tr, y_tr, ids_new, min_docs = 10) {
  t  <- tok |> filter(id %in% ids_tr)
  df <- t |> count(word, name = "docs") |> filter(docs >= min_docs)
  vocab <- df$word
  idf   <- setNames(log(length(ids_tr) / df$docs), vocab)
  mat <- function(ids) {
    x <- tok |> filter(id %in% ids, word %in% vocab) |>
      mutate(i = match(id, ids), j = match(word, vocab), w = log1p(n) * idf[word])
    sparseMatrix(i = x$i, j = x$j, x = x$w, dims = c(length(ids), length(vocab)))
  }
  m <- cv.glmnet(mat(ids_tr), y_tr, alpha = 0, nfolds = 5)
  as.numeric(predict(m, mat(ids_new), s = "lambda.min"))
}

# -----------------------------------------------------------------------------
# Construcción de variables: aprende con `tr` y transforma `tr` y `va`
# -----------------------------------------------------------------------------
construir <- function(tr, va, tok, umbral = 30, semilla = 1) {
  cols <- c(plat = "platforms", gen = "genres", pub = "publishers", dev = "developers")
  L_tr <- map(cols, \(c) lista(tr[[c]]))
  L_va <- map(cols, \(c) lista(va[[c]]))
  tabs <- map(L_tr, tabla)
  vocab <- map(tabs, \(t) names(t)[t >= umbral])

  med_anio <- median(tr$anio, na.rm = TRUE)
  anio_tr  <- coalesce(tr$anio, med_anio)
  mu_a <- mean(anio_tr); sd_a <- sd(anio_tr)
  med_sug <- median(tr$suggestions_count[tr$suggestions_count > 0])

  basicas <- function(d, L, es_train) {
    z   <- (coalesce(d$anio, med_anio) - mu_a) / sd_a
    sug <- if_else(d$suggestions_count == 0, med_sug, d$suggestions_count)
    fecha <- suppressWarnings(lubridate::dmy(d$released))
    e_pub <- experiencia(L$pub, tabs$pub, es_train)
    e_dev <- experiencia(L$dev, tabs$dev, es_train)
    cbind(
      anio_z = z, anio_z2 = z^2, anio_faltante = as.integer(is.na(d$anio)),
      fecha_1_enero = as.integer(!is.na(fecha) & lubridate::yday(fecha) == 1),
      sugerencias = sug, log_sugerencias = log1p(sug),
      sugerencias_cero = as.integer(d$suggestions_count == 0),
      exper_pub = e_pub, exper_dev = e_dev,
      pub_nuevo = as.integer(lengths(L$pub) > 0 & e_pub == 0),
      dev_nuevo = as.integer(lengths(L$dev) > 0 & e_dev == 0),
      autopublicado = as.integer(map2_lgl(L$dev, L$pub, \(a, b) length(intersect(a, b)) > 0)),
      genero_faltante = as.integer(lengths(L$gen) == 0),
      developer_faltante = as.integer(lengths(L$dev) == 0),
      publisher_faltante = as.integer(lengths(L$pub) == 0),
      n_plataformas = lengths(L$plat), n_generos = lengths(L$gen),
      n_publishers = lengths(L$pub), n_developers = lengths(L$dev),
      largo_desc = log1p(coalesce(nchar(d$description), 0L)),
      desc_faltante = as.integer(is.na(d$description)),
      largo_nombre = nchar(d$name),
      secuela = as.integer(str_detect(d$name, "\\b(2|3|4|5|II|III|IV|V)\\b|:")),
      multi_hot(L$plat, vocab$plat, "plat"), multi_hot(L$gen, vocab$gen, "gen"),
      multi_hot(L$pub,  vocab$pub,  "pub"),  multi_hot(L$dev, vocab$dev, "dev")
    )
  }
  X_tr <- basicas(tr, L_tr, TRUE)
  X_va <- basicas(va, L_va, FALSE)

  # Variables que usan el objetivo
  nombres_te <- c("te_pub", "te_dev", "te_plat", "te_gen", "texto")
  T_tr <- matrix(NA_real_, nrow(tr), length(nombres_te), dimnames = list(NULL, nombres_te))
  set.seed(semilla)
  internos <- createFolds(tr$rating, k = 5)
  for (f in internos) {
    a <- setdiff(seq_len(nrow(tr)), f)
    for (v in c("pub", "dev", "plat", "gen"))
      T_tr[f, paste0("te_", v)] <- te_aplicar(L_tr[[v]][f], te_ajustar(L_tr[[v]][a], tr$rating[a]))
    T_tr[f, "texto"] <- texto_puntuar(tok, tr$id[a], tr$rating[a], tr$id[f])
  }
  set.seed(semilla)
  T_va <- cbind(
    te_pub  = te_aplicar(L_va$pub,  te_ajustar(L_tr$pub,  tr$rating)),
    te_dev  = te_aplicar(L_va$dev,  te_ajustar(L_tr$dev,  tr$rating)),
    te_plat = te_aplicar(L_va$plat, te_ajustar(L_tr$plat, tr$rating)),
    te_gen  = te_aplicar(L_va$gen,  te_ajustar(L_tr$gen,  tr$rating)),
    texto   = texto_puntuar(tok, tr$id, tr$rating, va$id))

  X_tr <- cbind(X_tr, T_tr); X_va <- cbind(X_va, T_va)
  colnames(X_tr) <- colnames(X_va) <- make.unique(colnames(X_tr))
  # Columnas constantes en train se quitan (no aportan y rompen el escalado)
  var0 <- apply(X_tr, 2, \(x) var(x) == 0)
  list(X_tr = X_tr[, !var0], X_va = X_va[, !var0], y_tr = tr$rating, y_va = va$rating,
       id_tr = tr$id, id_va = va$id)
}

# Grupos de variables (para interpretar)
grupo_de <- function(v) case_when(
  str_starts(v, "plat_") | v %in% c("n_plataformas", "te_plat") ~ "Plataformas",
  str_starts(v, "gen_")  | v %in% c("n_generos", "te_gen", "genero_faltante") ~ "Géneros",
  str_starts(v, "pub_")  | v %in% c("n_publishers", "te_pub", "exper_pub", "pub_nuevo",
                                    "publisher_faltante") ~ "Editores",
  str_starts(v, "dev_")  | v %in% c("n_developers", "te_dev", "exper_dev", "dev_nuevo",
                                    "developer_faltante", "autopublicado") ~ "Desarrolladores",
  str_starts(v, "anio")  | v == "fecha_1_enero" ~ "Año",
  str_detect(v, "sugerencias") ~ "Sugerencias",
  v %in% c("texto", "largo_desc", "desc_faltante", "largo_nombre", "secuela") ~ "Texto y nombre",
  TRUE ~ "Otras")

# -----------------------------------------------------------------------------
# Modelos (cada uno: ajusta con X_tr, y_tr y predice X_va)
# -----------------------------------------------------------------------------
LAMBDAS <- 10^seq(-4, 0, length.out = 50)

pred_enet <- function(X_tr, y_tr, X_va, alpha, lambda = LAMBDAS) {
  m <- glmnet(X_tr, y_tr, alpha = alpha, lambda = lambda)
  p <- predict(m, X_va, s = lambda)
  colnames(p) <- lambda
  p
}

pred_rf <- function(X_tr, y_tr, X_va, mtry, min_nodo, arboles = 500, hilos = 1, semilla = 1) {
  m <- ranger(x = X_tr, y = y_tr, num.trees = arboles, mtry = min(mtry, ncol(X_tr)),
              min.node.size = min_nodo, num.threads = hilos, seed = semilla)
  predict(m, X_va, num.threads = hilos)$predictions
}

params_xgb <- function(cfg, hilos = 1) {
  list(objective = "reg:squarederror", eta = cfg$eta, max_depth = cfg$max_depth,
       min_child_weight = cfg$min_child_weight, subsample = cfg$subsample,
       colsample_bytree = cfg$colsample_bytree, lambda = cfg$lambda, nthread = hilos)
}
# Curva de RMSE de validación por iteración (para elegir el número de árboles por CV)
curva_xgb <- function(X_tr, y_tr, X_va, y_va, cfg, rondas, hilos = 1, semilla = 1) {
  set.seed(semilla)
  m <- xgb.train(params_xgb(cfg, hilos), xgb.DMatrix(X_tr, label = y_tr), nrounds = rondas,
                 evals = list(va = xgb.DMatrix(X_va, label = y_va)), verbose = 0)
  attributes(m)$evaluation_log$va_rmse
}
ajustar_xgb <- function(X_tr, y_tr, cfg, rondas, hilos = 1, semilla = 1) {
  set.seed(semilla)
  xgb.train(params_xgb(cfg, hilos), xgb.DMatrix(X_tr, label = y_tr), nrounds = rondas, verbose = 0)
}
pred_xgb <- function(X_tr, y_tr, X_va, cfg, rondas, hilos = 1, semilla = 1) {
  predict(ajustar_xgb(X_tr, y_tr, cfg, rondas, hilos, semilla), xgb.DMatrix(X_va))
}

pred_svm <- function(X_tr, y_tr, X_va, cost, gamma, epsilon) {
  m <- svm(X_tr, y_tr, type = "eps-regression", kernel = "radial",
           cost = cost, gamma = gamma, epsilon = epsilon, cachesize = 500)
  as.numeric(predict(m, X_va))
}

# Red neuronal de una capa oculta, promediando 3 semillas (como avNNet de caret).
# Predictores y objetivo se estandarizan con train.
pred_nnet <- function(X_tr, y_tr, X_va, size, decay, semillas = 1:3) {
  mu <- colMeans(X_tr); s <- apply(X_tr, 2, sd)
  A <- scale(X_tr, mu, s); B <- scale(X_va, mu, s)
  my <- mean(y_tr); sy <- sd(y_tr)
  p <- sapply(semillas, \(k) {
    set.seed(k)
    m <- nnet(A, (y_tr - my) / sy, size = size, decay = decay, linout = TRUE,
              maxit = 500, MaxNWts = 100000, trace = FALSE)
    as.numeric(predict(m, B))
  })
  my + sy * rowMeans(p)
}

# -----------------------------------------------------------------------------
# Stacking: pesos no negativos que suman 1 (mínimos cuadrados con restricciones)
# -----------------------------------------------------------------------------
pesos_stack <- function(P, y) {
  k <- ncol(P)
  D <- crossprod(P) + diag(1e-8, k)
  d <- crossprod(P, y)
  A <- cbind(rep(1, k), diag(k))            # suma = 1, cada peso >= 0
  w <- quadprog::solve.QP(D, d, A, c(1, rep(0, k)), meq = 1)$solution
  setNames(pmax(w, 0) / sum(pmax(w, 0)), colnames(P))
}
