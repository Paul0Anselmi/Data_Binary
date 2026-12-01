# =============================================================================
# Replicação em R da análise de inadimplência (MLG binário)
#
# Reproduz com funções nativas do R (glm, step, drop1, hatvalues, ...) os
# passos principais do notebook Python e confere se os resultados coincidem:
#   PARTE A (modelo explicativo, 30.000 clientes):
#     stepwise BIC, TRV das interações, drop1 (TRV por termo), razões de chances;
#   PARTE B (modelo preditivo, treino/teste):
#     stepwise BIC com logito e log-log, comparação de ligações, diagnóstico
#     (alavancagem, t_Di, resíduo quantílico, Cook, envelope), HL e AUC.
#
# Uso (a partir da raiz do repositório):
#   Rscript R/analise_credito.R
# Pacotes: readxl e pROC (install.packages(c("readxl", "pROC"))).
# O notebook Python deve ter sido executado antes, pois este script lê
# results/ids_treino.csv, results/explicativo_coeficientes.csv e
# results/preditivo_coeficientes.csv.
# =============================================================================

suppressPackageStartupMessages({
  library(readxl)
  library(pROC)
})
set.seed(2026)
dir.create("R/figuras", showWarnings = FALSE)
dir.create("R/output", showWarnings = FALSE)

# ---------------------------------------------------------------- 1. dados ---
bruto <- read_excel("data/raw/default_credit_card_clients.xls", skip = 1)
names(bruto)[names(bruto) == "default payment next month"] <- "y"

meses <- c("set", "ago", "jul", "jun", "mai", "abr")
d <- data.frame(id = bruto$ID, inadimplente = bruto$y)
d$limite <- bruto$LIMIT_BAL / 1000
d$log_limite <- log(d$limite / 140)
d$sexo <- factor(ifelse(bruto$SEX == 1, "masculino", "feminino"), levels = c("feminino", "masculino"))
esc <- c("1" = "pos_graduacao", "2" = "universitario", "3" = "ensino_medio")
d$escolaridade <- factor(ifelse(as.character(bruto$EDUCATION) %in% names(esc), esc[as.character(bruto$EDUCATION)], "outros"),
                         levels = c("pos_graduacao", "universitario", "ensino_medio", "outros"))
d$estado_civil <- factor(ifelse(bruto$MARRIAGE == 1, "casado", ifelse(bruto$MARRIAGE == 2, "solteiro", "outros")),
                         levels = c("casado", "solteiro", "outros"))
d$idade10 <- (bruto$AGE - 35) / 10
st <- pmin(bruto$PAY_0, 3)
d$status_set <- factor(c("-2" = "sem_uso", "-1" = "pago_integral", "0" = "rotativo", "1" = "atraso_1m",
                         "2" = "atraso_2m", "3" = "atraso_3m_mais")[as.character(st)],
                       levels = c("rotativo", "sem_uso", "pago_integral", "atraso_1m", "atraso_2m", "atraso_3m_mais"))
atrasos <- sapply(2:6, function(k) pmax(bruto[[paste0("PAY_", k)]], 0))
n_meses <- pmin(rowSums(atrasos > 0), 4)
d$meses_atraso <- factor(c("0", "1", "2", "3", "4_5")[n_meses + 1], levels = c("0", "1", "2", "3", "4_5"))
d$utilizacao <- pmin(pmax(bruto$BILL_AMT1 / bruto$LIMIT_BAL, -0.5), 2)
d$tend_fatura <- pmin(pmax((bruto$BILL_AMT1 - bruto$BILL_AMT6) / bruto$LIMIT_BAL, -2), 2)
for (k in 1:6) d[[paste0("log_pag_", meses[k])]] <- log1p(pmax(bruto[[paste0("PAY_AMT", k)]], 0))
pag <- sapply(1:6, function(k) pmax(bruto[[paste0("PAY_AMT", k)]], 0))
d$log_pag_medio <- log1p(rowMeans(pag))
d$sem_fatura <- as.numeric(bruto$BILL_AMT1 <= 0)
d$atraso_grave <- as.numeric(d$status_set %in% c("atraso_2m", "atraso_3m_mais"))
d$grave_x_limite <- d$atraso_grave * d$log_limite
d$grave_x_historico <- d$atraso_grave * as.numeric(d$meses_atraso != "0")
d$adimplente <- 1 - d$inadimplente

traduz <- function(x) gsub("\\[T\\.", "", gsub("\\]", "", x))
compara <- function(fit_r, arquivo_py, sinal = 1) {
  py <- read.csv(arquivo_py, row.names = 1)
  beta_r <- sinal * coef(fit_r)
  idx <- match(traduz(rownames(py)), gsub("^\\(Intercept\\)$", "Intercept", names(beta_r)))
  out <- data.frame(termo = rownames(py), python = py$estimativa, R = as.numeric(beta_r[idx]))
  out$diferenca_abs <- abs(out$python - out$R)
  out
}

# =============================================================================
# PARTE A: modelo explicativo (logito, 30.000 clientes)
# =============================================================================
cand_exp <- c("log_limite", "sexo", "escolaridade", "estado_civil", "idade10", "status_set", "meses_atraso",
              "utilizacao", "sem_fatura", "tend_fatura", "log_pag_medio")
N <- nrow(d)
completo_exp <- glm(as.formula(paste("inadimplente ~", paste(cand_exp, collapse = " + "))), family = binomial, data = d)
step_exp <- step(completo_exp, direction = "both", k = log(N), trace = 0)
cat("\n[A] Stepwise BIC (efeitos principais):\n"); print(attr(terms(step_exp), "term.labels"))
exp_int <- update(step_exp, . ~ . + grave_x_limite + grave_x_historico)
cat("\n[A] TRV das interações:\n"); print(anova(step_exp, exp_int, test = "Chisq"))
step_exp2 <- step(update(completo_exp, . ~ . + grave_x_limite + grave_x_historico), direction = "both", k = log(N), trace = 0)
cat("\n[A] Stepwise BIC com interações disponíveis:\n"); print(attr(terms(step_exp2), "term.labels"))
explicativo <- step_exp2
cat(sprintf("[A] AIC = %.2f | BIC = %.2f\n", AIC(explicativo), BIC(explicativo)))
cat("\n[A] TRV por termo (drop1):\n"); print(drop1(explicativo, test = "Chisq"))
rc <- exp(cbind(RC = coef(explicativo), confint.default(explicativo)))
cat("\n[A] Razões de chances (IC 95% de Wald):\n"); print(round(rc, 3))
comp_exp <- compara(explicativo, "results/explicativo_coeficientes.csv")
write.csv(comp_exp, "R/output/comparacao_explicativo_python_r.csv", row.names = FALSE)
cat(sprintf("[A] Maior diferença absoluta entre coeficientes Python x R: %.2e\n", max(comp_exp$diferenca_abs)))

ids_treino <- read.csv("results/ids_treino.csv")$id
treino <- d[d$id %in% ids_treino, ]
teste <- d[!d$id %in% ids_treino, ]
cat(sprintf("treino: %d | teste: %d | taxa treino: %.4f\n", nrow(treino), nrow(teste), mean(treino$inadimplente)))

candidatas <- c("log_limite", "sexo", "escolaridade", "estado_civil", "idade10", "status_set", "meses_atraso",
                "utilizacao", "tend_fatura", paste0("log_pag_", meses), "status_set:log_limite")
f_completo <- as.formula(paste("inadimplente ~", paste(candidatas, collapse = " + ")))
n <- nrow(treino)

# =============================================================================
# PARTE B: modelo preditivo (treino/teste)
# =============================================================================
# ------------------------------------------------- 2. stepwise BIC (logito) ---
completo_logit <- glm(f_completo, family = binomial("logit"), data = treino)
step_logit <- step(completo_logit, direction = "both", k = log(n), trace = 0)
cat("\nStepwise BIC (logito) - termos:\n"); print(attr(terms(step_logit), "term.labels"))

# --------------------------------------------- 3. comparação de ligações -----
# O R não traz a ligação log-log pronta. Como P(y=1) = exp{-exp(-eta)} equivale a
# P(y=0) = 1 - exp{-exp(-eta)}, ajustamos complemento log-log para (1 - y): os
# coeficientes são os da log-log com sinal trocado e a verossimilhança é a mesma.
termos_logit <- attr(terms(step_logit), "term.labels")
f_logit <- as.formula(paste("inadimplente ~", paste(termos_logit, collapse = " + ")))
f_logit_inv <- update(f_logit, adimplente ~ .)
lig <- list(
  logito  = glm(f_logit, family = binomial("logit"), data = treino),
  probito = glm(f_logit, family = binomial("probit"), data = treino),
  cauchit = glm(f_logit, family = binomial("cauchit"), data = treino),
  cloglog = glm(f_logit, family = binomial("cloglog"), data = treino),
  loglog  = glm(f_logit_inv, family = binomial("cloglog"), data = treino)
)
tab_lig <- data.frame(ligacao = names(lig), AIC = sapply(lig, AIC), BIC = sapply(lig, BIC))
tab_lig <- tab_lig[order(tab_lig$AIC), ]
cat("\nComparação de ligações (termos do logito):\n"); print(tab_lig, row.names = FALSE)

# ------------------------------------------------ 4. stepwise BIC (log-log) ---
completo_ll <- glm(update(f_completo, adimplente ~ .), family = binomial("cloglog"), data = treino)
step_ll <- step(completo_ll, direction = "both", k = log(n), trace = 0)
final <- step_ll
cat("\nStepwise BIC (log-log) - termos do modelo final:\n"); print(attr(terms(final), "term.labels"))
cat(sprintf("AIC = %.2f | BIC = %.2f\n", AIC(final), BIC(final)))

# Coeficientes na parametrização log-log para inadimplência (sinal trocado)
comp <- compara(final, "results/preditivo_coeficientes.csv", sinal = -1)
write.csv(comp, "R/output/comparacao_preditivo_python_r.csv", row.names = FALSE)
cat(sprintf("\nMaior diferença absoluta entre coeficientes Python x R: %.2e\n", max(comp$diferenca_abs)))

# --------------------------------------------------------- 5. diagnóstico ----
mu <- 1 - fitted(final)                                   # P(inadimplente)
y <- treino$inadimplente
h <- hatvalues(final)
tD <- -residuals(final, type = "deviance") / sqrt(1 - h)  # sinal referente a y = inadimplente
tS <- -residuals(final, type = "pearson") / sqrt(1 - h)
cook <- h / (1 - h) * tS^2
res_quantilico <- function(y, mu) {
  a <- ifelse(y == 1, 1 - mu, 0); b <- ifelse(y == 1, 1, 1 - mu)
  qnorm(pmin(pmax(runif(length(y), a, b), 1e-12), 1 - 1e-12))
}
rq <- res_quantilico(y, mu)
cat(sprintf("max h = %.4f | |tD|>3: %d | |rq|>3: %d (esperado %.0f) | max Cook = %.4f\n",
            max(h), sum(abs(tD) > 3), sum(abs(rq) > 3), 0.0027 * n, max(cook)))

# Envelope simulado meio-normal para |tD| (Paula: média dos percentis 2-3 e 97-98, m = 100)
X <- model.matrix(final)
envelope_meio_normal <- function(m = 100) {
  sims <- matrix(NA, n, m)
  for (j in 1:m) {
    ys <- rbinom(n, 1, 1 - mu)                            # simula "adimplente"
    fs <- glm.fit(X, ys, family = binomial("cloglog"))
    hs <- rowSums(qr.Q(fs$qr)^2)                          # diagonal de H = W^1/2 X (X'WX)^-1 X' W^1/2
    ms <- pmin(pmax(fs$fitted.values, 1e-12), 1 - 1e-12)
    dev <- sqrt(-2 * (ys * log(ms) + (1 - ys) * log(1 - ms)))
    sims[, j] <- sort(dev / sqrt(1 - hs))
  }
  inf <- apply(sims, 1, function(v) mean(quantile(v, c(0.02, 0.03))))
  sup <- apply(sims, 1, function(v) mean(quantile(v, c(0.97, 0.98))))
  med <- apply(sims, 1, median)
  list(inf = inf, sup = sup, med = med)
}
env <- envelope_meio_normal(100)
obs <- sort(abs(tD))
teo <- qnorm((n + 1:n + 0.5) / (2 * n + 9 / 8))
fora <- mean(obs < env$inf | obs > env$sup)
cat(sprintf("Envelope meio-normal (Paula, m=100): %.2f%% dos pontos fora\n", 100 * fora))

png("R/figuras/diagnostico_modelo_final.png", width = 1500, height = 1000, res = 130)
par(mfrow = c(2, 3), mar = c(4, 4, 2.5, 1))
plot(h, pch = 20, cex = 0.3, col = "#2a78d6", main = "Alavancagem h_ii", xlab = "índice", ylab = "h_ii")
abline(h = 2 * length(coef(final)) / n, lty = 2, col = "#eb6834")
plot(tD, pch = 20, cex = 0.3, col = "#2a78d6", main = "Resíduo deviance estudentizado", xlab = "índice", ylab = "t_Di")
abline(h = c(-3, 3), lty = 2, col = "#eb6834")
plot(cook, pch = 20, cex = 0.3, col = "#2a78d6", main = "Distância de Cook", xlab = "índice", ylab = "LD_i")
plot(mu, rq, pch = 20, cex = 0.3, col = "#2a78d6", main = "Resíduo quantílico x ajustado", xlab = "mu", ylab = "resíduo quantílico")
abline(h = c(-3, 3), lty = 2, col = "#eb6834")
qqnorm(rq, pch = 20, cex = 0.3, col = "#2a78d6", main = "Q-Q normal do resíduo quantílico"); qqline(rq, col = "#eb6834")
plot(teo, obs, pch = 20, cex = 0.3, col = "#2a78d6", main = sprintf("Envelope meio-normal |t_Di| (%.1f%% fora)", 100 * fora),
     xlab = "quantis meio-normais", ylab = "|t_Di| ordenado")
lines(teo, env$inf, col = "grey40"); lines(teo, env$sup, col = "grey40"); lines(teo, env$med, col = "#e34948", lty = 2)
dev.off()

# ------------------------------------------- 6. qualidade e poder preditivo ---
hosmer_lemeshow <- function(y, mu, g = 10) {
  grupo <- cut(rank(mu, ties.method = "first"), g, labels = FALSE)
  O <- tapply(y, grupo, sum); N <- tapply(y, grupo, length); M <- tapply(mu, grupo, mean)
  Q <- sum((O - N * M)^2 / (N * M * (1 - M)))
  c(Q_HL = Q, p_valor = pchisq(Q, g - 2, lower.tail = FALSE))
}
p_teste <- 1 - predict(final, newdata = teste, type = "response")
cat("\nHosmer-Lemeshow treino:\n"); print(round(hosmer_lemeshow(y, mu), 4))
cat("Hosmer-Lemeshow teste:\n"); print(round(hosmer_lemeshow(teste$inadimplente, p_teste), 4))
auc_teste <- as.numeric(auc(roc(teste$inadimplente, p_teste, quiet = TRUE)))
cat(sprintf("AUC no teste (pROC): %.4f\n", auc_teste))

resumo <- data.frame(
  medida = c("[A] AIC explicativo", "[A] max |coef Python - coef R|", "[B] AIC preditivo", "[B] BIC preditivo",
             "[B] AUC teste", "[B] Q_HL treino", "[B] max |coef Python - coef R|", "[B] envelope % fora"),
  valor = c(AIC(explicativo), max(comp_exp$diferenca_abs), AIC(final), BIC(final), auc_teste,
            hosmer_lemeshow(y, mu)[1], max(comp$diferenca_abs), 100 * fora)
)
write.csv(resumo, "R/output/resumo_validacao_R.csv", row.names = FALSE)
print(resumo, row.names = FALSE)
