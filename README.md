# Quem vai deixar de pagar a fatura?
### Modelos Lineares Generalizados para resposta binária aplicados a risco de crédito

Este projeto é uma análise estatística completa de **inadimplência em cartão de crédito** com um **MLG para
resposta binária (Bernoulli)**. Ele percorre análise descritiva, seleção de variáveis por *stepwise*,
análise de resíduos, correções de especificação, escolha da função de ligação, qualidade do ajuste,
poder preditivo e tradução dos resultados em decisões de crédito.

O trabalho foi feito para a disciplina de **Modelos Lineares Generalizados**. A análise principal está em
**Python** e há uma replicação em **R** que confirma os resultados. Tudo é reprodutível a partir deste
repositório.

<p align="center">
  <img src="figures/01_inadimplencia_por_status.png" width="720">
</p>

---

## Resumo em 30 segundos

| | |
|---|---|
| **Dados** | 30.000 clientes de cartão de um banco de Taiwan (abr–set/2005). Resposta: inadimplência em out/2005 (22,1%) |
| **Modelo final** | MLG Bernoulli com **ligação log-log** e 11 termos selecionados por **stepwise BIC** |
| **Desempenho (teste, 9.000 clientes)** | AUC **0,792**, Gini 0,58, KS 0,44, contra AUC 0,739 do modelo ingênuo |
| **Qualidade do ajuste** | menor AIC e BIC entre os candidatos de MLG; Hosmer-Lemeshow não rejeita no treino (p = 0,24); envelopes simulados limpos |
| **Valor para o negócio** | os 10% mais arriscados têm **70% de inadimplência** (lift 3,1); custo esperado **52% menor** que aprovar todos e **11% menor** que o modelo ingênuo |

### A história em quatro atos

1. **Um modelo "ingênuo"** com as 23 variáveis originais tem AUC de 0,74, mas não se sustenta: trata
   códigos como números (escolaridade, situação de pagamento) e sofre de multicolinearidade forte (VIF
   de até 26 nas faturas).
2. **Corrigindo as variáveis e selecionando por stepwise**, as três direções (forward, backward e ambos)
   convergem para o mesmo modelo. O BIC escolhe 11 termos e o AIC 17, **com a mesma AUC no teste**, e
   ficamos com o modelo parcimonioso.
3. **A análise de resíduos mostra o que falta.** Os resíduos agrupados revelam que o atraso entrava de
   forma linear e superestimava o risco de quem tinha atraso longo. O padrão em "S" contra μ̂ apontava a
   **função de ligação**: a **log-log**, que se aproxima de 1 devagar, reduz o AIC em 57 pontos em relação
   ao logito, melhora a calibração e torna desnecessária uma interação que só compensava a ligação errada.
4. **O modelo vira decisão.** Os efeitos são traduzidos em pontos percentuais de probabilidade, o ponto
   de corte é escolhido por custo (não 0,5) e a curva de ganhos mostra quanto risco o banco evita ao
   priorizar clientes pelo escore.

<p align="center">
  <img src="figures/06_escolha_da_ligacao.png" width="820"><br>
  <em>Resíduo médio por faixa de μ̂: o "S" do logito (esquerda) praticamente desaparece com a log-log (direita).</em>
</p>

<p align="center">
  <img src="figures/09_envelopes_simulados.png" width="900"><br>
  <em>Envelopes simulados do modelo final: |t<sub>Di</sub>| meio-normal (Paula e Atkinson) e resíduo quantílico aleatorizado.</em>
</p>

<p align="center">
  <img src="figures/12_efeitos_na_probabilidade.png" width="620">
  <img src="figures/14_ganhos_por_faixa.png" width="820">
</p>

---

## Placar dos modelos (conjunto de teste)

| Modelo | Parâmetros | AIC | BIC | AUC | KS | Q<sub>HL</sub> teste |
|---|---:|---:|---:|---:|---:|---:|
| 1. Ingênuo (23 originais, logito) | 24 | 19.685 | 19.876 | 0,739 | 0,409 | 261,8 |
| 2. Completo tratado (logito) | 27 | 18.409 | 18.623 | 0,789 | 0,438 | 53,3 |
| 3. Stepwise AIC (logito) | 25 | 18.405 | 18.604 | 0,789 | 0,438 | 55,1 |
| 4. Stepwise BIC (logito) | 18 | 18.432 | 18.576 | 0,789 | 0,436 | 61,4 |
| 5. Corrigido + stepwise BIC (logito) | 26 | 18.300 | 18.507 | 0,792 | 0,447 | 44,0 |
| 6. Corrigido + stepwise BIC (probito) | 26 | 18.291 | 18.498 | 0,793 | 0,446 | 35,5 |
| 7. Lasso (logito L1, CV) | 29 | – | – | 0,792 | 0,448 | 53,0 |
| **8. FINAL: corrigido + stepwise BIC (log-log)** | **21** | **18.261** | **18.428** | **0,792** | 0,437 | **30,8** |

> Entre os modelos corrigidos (5 a 8), a capacidade de **ordenar** clientes é praticamente a mesma. O que
> separa o modelo final é **ajuste e parcimônia**: menor BIC, melhor calibração, diagnóstico limpo e
> menos parâmetros. A tabela completa é gerada em [`results/comparacao_modelos.csv`](results/comparacao_modelos.csv).

---

## Estrutura do repositório

```
Data_Binary/
├── notebooks/
│   └── analise_credito.ipynb     <- A ANÁLISE COMPLETA, executada, com narrativa (comece por aqui)
├── src/mlg_binario/              <- biblioteca Python reutilizável
│   ├── dados.py                  <- leitura, limpeza, engenharia de variáveis, divisão treino/teste
│   ├── selecao.py                <- ajuste, AIC/BIC/HQC/AICc, TRV, stepwise, VIF, efeitos na probabilidade
│   ├── diagnostico.py            <- h_ii, resíduos (tS, tD, Williams, quantílico), Cook, envelopes, resíduos agrupados
│   ├── metricas.py               <- Hosmer-Lemeshow, pseudo-R², ROC/AUC, KS, matriz de confusão, ganhos
│   └── graficos.py               <- estilo visual dos gráficos
├── R/
│   ├── analise_credito.R         <- replicação em R (glm + step) e checagem contra o Python
│   ├── figuras/                  <- diagnóstico gerado pelo R
│   └── output/                   <- comparação de coeficientes Python x R
├── data/raw/                     <- dados originais da UCI (.xls)
├── figures/                      <- todos os gráficos do notebook (PNG)
├── results/                      <- tabelas exportadas (coeficientes, efeitos, placar, ganhos...)
├── pyproject.toml / requirements.txt
└── README.md
```

---

## Como reproduzir

### Python (análise principal)

```bash
git clone https://github.com/Paul0Anselmi/Data_Binary.git
cd Data_Binary
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt      # instala as dependências e a biblioteca mlg_binario
jupyter nbconvert --to notebook --execute --inplace notebooks/analise_credito.ipynb
```

Ou simplesmente abra `notebooks/analise_credito.ipynb` no Jupyter ou no VS Code e rode todas as
células (cerca de 2 minutos). A semente fixa (2026) garante os mesmos números.

### R (replicação)

Execute depois do notebook, porque o script reutiliza a mesma divisão treino/teste:

```bash
Rscript -e 'install.packages(c("readxl", "pROC"))'
Rscript R/analise_credito.R
```

O script refaz a seleção com `step(k = log(n))`, compara as cinco ligações, ajusta o modelo log-log
(no R, via complemento log-log para 1 − y, que é equivalente), recalcula o diagnóstico e salva em
`R/output/` a diferença entre os coeficientes estimados no R e no Python.

**Validação cruzada Python × R** (mesma divisão treino/teste):

| Verificação | Python (`statsmodels`) | R (`glm` + `step`) |
|---|---|---|
| Termos do stepwise BIC (logito) | 12, com `status_set:log_limite` | os mesmos 12 |
| Melhor ligação por AIC | log-log (18.242,9) | log-log (18.242,9) |
| Termos do stepwise BIC (log-log) | 11 | os mesmos 11 |
| AIC / BIC do modelo final | 18.261,2 / 18.428,2 | 18.261,2 / 18.428,2 |
| Maior diferença entre coeficientes | – | 3,3 × 10⁻⁶ |
| Hosmer-Lemeshow treino | Q = 10,44 (p = 0,235) | Q = 10,44 (p = 0,235) |
| AUC no teste | 0,7919 | 0,7919 (`pROC`) |

<p align="center"><img src="R/figuras/diagnostico_modelo_final.png" width="760"><br><em>Diagnóstico do modelo final refeito no R.</em></p>

---

## Como usar a biblioteca `mlg_binario`

A biblioteca é genérica: funciona com qualquer `DataFrame` que tenha uma resposta 0/1.

```python
from mlg_binario import dados, selecao, diagnostico, metricas

# 1. Dados (ou use o seu próprio DataFrame)
d = dados.preparar_dados(dados.carregar_dados())
treino, teste = dados.dividir_treino_teste(d, prop_teste=0.3, semente=2026)

# 2. Seleção stepwise (forward | backward | ambos) por AIC, BIC, HQC ou AICc,
#    com qualquer ligação: logito, probito, cauchit, cloglog, loglog
sel = selecao.stepwise(treino, "inadimplente", dados.CANDIDATAS_CORRIGIDAS,
                       direcao="ambos", criterio="BIC", ligacao="loglog")
modelo = sel.ajuste
print(sel.termos, selecao.criterios(modelo))
print(selecao.tabela_coeficientes(modelo, razao_chances=False))

# 3. Diagnóstico
r = diagnostico.residuos(modelo)            # h, tS, tD, tG (Williams), quantílico, Cook
env = diagnostico.envelope(modelo, tipo="quantilico", meio_normal=False, m=100, metodo="paula")
diagnostico.grafico_envelope(env)
tab = diagnostico.residuos_agrupados(treino["idade10"], r["y"], r["mu"], n_grupos=20)
diagnostico.grafico_residuos_agrupados(tab, xlabel="idade10")

# 4. Qualidade do ajuste e poder preditivo
p = modelo.predict(teste)
metricas.hosmer_lemeshow(teste["inadimplente"], p)
metricas.pseudo_r2(modelo)
metricas.resumo_preditivo(teste["inadimplente"], p)     # AUC, Gini, KS, Brier
metricas.tabela_ganhos(teste["inadimplente"], p)        # faixas de risco, captura, lift

# 5. Interpretação em pontos percentuais (para qualquer ligação)
selecao.efeitos_probabilidade(modelo, treino, {"utilizacao": (0.5, "+50 p.p. de uso")})
```

---

## Metodologia e material do curso

| Etapa | Técnica | Onde está |
|---|---|---|
| Distribuição e ligação | Bernoulli; logito, probito, cauchit, cloglog e log-log | notebook §3 e §7 |
| Estimação e testes | IRLS, Wald, razão de verossimilhanças | `selecao.ajustar`, `selecao.teste_rv` |
| Forma de entrada das covariáveis | recodificação, log, razões, categorização do atraso | `dados.preparar_dados`, §2 e §6 |
| Multicolinearidade | correlação e VIF | `selecao.vif`, §2 |
| Seleção de modelos | AIC, BIC, HQC, AICc; forward, backward e stepwise (com princípio da marginalidade); lasso | `selecao.stepwise`, §5, §6 e §10 |
| Pontos alavanca | h<sub>ii</sub> = diag(W<sup>½</sup>X(X'WX)<sup>-1</sup>X'W<sup>½</sup>) | `diagnostico.alavancagem` |
| Resíduos | Pearson estudentizado, deviance estudentizado, Williams, **quantílico aleatorizado** (Dunn & Smyth, 1996) | `diagnostico.residuos` |
| Influência | Cook LD<sub>i</sub> ≈ h<sub>ii</sub>/(1−h<sub>ii</sub>)·t<sub>Si</sub>²; reajuste sem pontos influentes | `diagnostico.influencia_coeficientes` |
| Gráficos de probabilidade | normal e meio-normal com **envelope simulado** (Atkinson, Everitt, Paula) | `diagnostico.envelope` |
| Suposições | resíduos contra μ̂, contra preditoras presentes e ausentes, contra a ordem | `diagnostico.residuos_agrupados`, §6 e §8 |
| Medidas resumo | função desvio, pseudo-R² (Cox-Snell, Nagelkerke) | `metricas.pseudo_r2`, §9 |
| Dados binários | Hosmer-Lemeshow (e versão em subamostras para n grande), matriz de confusão, sensibilidade, especificidade, acurácia, F1, ROC/AUC | `metricas`, §9 e §13 |

### Correções feitas ao longo da análise

1. **Qualidade dos dados:** códigos não documentados de escolaridade e estado civil agrupados em "outros".
2. **Multicolinearidade:** as seis faturas (r até 0,95) foram trocadas por utilização e tendência da dívida.
3. **Forma de entrada:** a situação de pagamento entra como categoria, e o histórico de atraso como
   contagem categórica, porque o efeito satura (achado da análise de resíduos).
4. **Função de ligação:** de logito para log-log, a partir do padrão sistemático dos resíduos contra μ̂.
5. **Princípio da marginalidade no stepwise:** uma interação só entra com os efeitos principais.
6. **Hosmer-Lemeshow para n grande:** o teste também é aplicado em subamostras (Paul, Pennell & Lemeshow, 2013).
7. **Ponto de corte:** escolhido por custo (5:1) e pelo índice de Youden, não pelo 0,5 padrão, porque a classe é desbalanceada.

---

## Limitações

* Os dados são de 2005 e de um único banco em Taiwan, com apenas 6 meses de histórico.
* A validação é aleatória (treino/teste), não temporal (*out-of-time*).
* A relação de custo 5:1 usada na simulação é ilustrativa.
* Variáveis como sexo e idade exigem avaliação de viés e de conformidade regulatória antes de qualquer uso real.

## Referências

* Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480. Dados: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (CC BY 4.0).
* Dunn, P. K., & Smyth, G. K. (1996). Randomized quantile residuals. *Journal of Computational and Graphical Statistics*, 5(3), 236–244.
* Atkinson, A. C. (1981). Two graphical displays for outlying and influential observations in regression. *Biometrika*, 68(1), 13–20.
* Paula, G. A. (2013). *Modelos de Regressão com Apoio Computacional*. IME-USP.
* Nagelkerke, N. J. D. (1991). A note on a general definition of the coefficient of determination. *Biometrika*, 78(3), 691–692.
* Hosmer, D. W., & Lemeshow, S. (1980). Goodness of fit tests for the multiple logistic regression model. *Communications in Statistics*, 9(10), 1043–1069.
* Paul, P., Pennell, M. L., & Lemeshow, S. (2013). Standardizing the power of the Hosmer-Lemeshow goodness of fit test in large data sets. *Statistics in Medicine*, 32(1), 67–80.

## Licença

Código sob a licença do repositório (ver [`LICENSE`](LICENSE)). Os dados pertencem aos autores originais
e são redistribuídos conforme a licença CC BY 4.0 da UCI.
