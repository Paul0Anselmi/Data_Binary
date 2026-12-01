# Por que um cliente deixa de pagar a fatura?
### Modelos Lineares Generalizados para resposta binária: explicar e prever a inadimplência no cartão de crédito

Este projeto é uma análise estatística completa de **inadimplência em cartão de crédito** com **MLGs para
resposta binária (Bernoulli)**. O foco está em **explicar**: quais fatores estão associados ao risco, em que
direção e com que intensidade. Para isso usamos um modelo que **respeita os pressupostos** do MLG,
verificados por análise de resíduos. Um segundo modelo, construído só para **classificar**, confirma que
a explicação também prevê bem.

O trabalho foi feito para a disciplina de **Modelos Lineares Generalizados**. A análise principal está em
**Python** e há uma replicação em **R** que confirma os resultados. Tudo é reprodutível a partir deste
repositório.

<p align="center">
  <img src="figures/01_inadimplencia_por_status.png" width="720">
</p>

---

## Dois objetivos, dois modelos

| | **Parte A: modelo explicativo** (foco) | **Parte B: modelo preditivo** |
|---|---|---|
| Pergunta | *Por que* e *quanto* cada fator altera o risco? | *Quem* vai inadimplir? |
| Modelo | Bernoulli, **ligação logito**, 11 termos com 2 interações | Bernoulli, ligação **log-log**, 11 termos |
| Dados | os 30.000 clientes | treino (70%) e teste (30%) |
| Seleção | stepwise BIC, TRV e correções guiadas pelos resíduos | stepwise (forward, backward e ambos; AIC e BIC), 5 ligações, lasso |
| Validação | diagnóstico completo (h<sub>ii</sub>, t<sub>Di</sub>, resíduo quantílico, Cook, envelopes, influência) e robustez à ligação | AUC, KS, calibração e curva de ganhos no teste |
| Saída | **razões de chances com IC**, TRV por fator, efeitos condicionais, perfis | escore, ponto de corte por custo, ganhos |

---

## Parte A: o que explica a inadimplência

### Razões de chances do modelo explicativo (30.000 clientes)

| Fator | Comparação | RC | IC 95% |
|---|---|---:|---|
| **Situação em setembro** | 2 meses de atraso vs rotativo (sem histórico) | **15,0** | 12,7 – 17,8 |
| | 3+ meses de atraso vs rotativo (sem histórico) | 11,9 | 8,9 – 16,0 |
| | 1 mês de atraso vs rotativo | 1,63 | 1,45 – 1,83 |
| | pagou integralmente vs rotativo | 1,70 | 1,53 – 1,88 |
| **Histórico (abr–ago)**, cliente sem atraso grave | 1 / 2 / 3 / 4–5 meses com atraso vs nenhum | 2,1 / 2,8 / 3,8 / **4,2** | todos > 1 |
| **Limite de crédito**, cliente sem atraso grave | limite 2x maior | **0,87** | 0,84 – 0,89 |
| **Uso do limite** | 100% vs 0% do limite usado | 1,42 | 1,28 – 1,58 |
| **Fatura zerada ou credora** | sim vs não | 1,51 | 1,30 – 1,76 |
| **Pagamento médio mensal** | pagamento 2x maior | 0,92 | |
| Sexo | masculino vs feminino | 1,13 | 1,06 – 1,20 |
| Estado civil | solteiro vs casado | 0,83 | 0,77 – 0,88 |

### As interações contam a parte mais interessante da história

O diagnóstico do modelo inicial mostrou que ele **somava** os riscos da situação atual e do histórico e,
com isso, errava justamente nos piores perfis. As duas interações que corrigem isso (TRV: p < 10⁻⁹) têm
leitura direta:

| Efeito | Cliente em dia ou com 1 mês de atraso | Cliente em **atraso grave** (2+ meses) |
|---|---:|---:|
| Limite 2x maior | RC 0,87 (protege) | RC 1,07 (deixa de proteger) |
| 4–5 meses de histórico de atraso | RC 4,2 | RC 1,9 |

> **Quando o cliente já está em atraso grave, nem o histórico nem o limite acrescentam muita informação:**
> o risco já está "dado" pela situação atual. Para quem está em dia, um limite alto indica bom perfil;
> para quem está atrasado, indica dívida maior.

<p align="center">
  <img src="figures/04_diagnostico_modelo_inicial.png" width="900"><br>
  <em>Diagnóstico do modelo inicial: resíduos sistemáticos contra μ̂ e erros nas células atraso grave × histórico, que motivaram as interações.</em>
</p>

<p align="center">
  <img src="figures/07_envelopes_modelo_explicativo.png" width="900"><br>
  <em>Envelopes simulados do modelo explicativo final: |t<sub>Di</sub>| meio-normal (Paula e Atkinson) e resíduo quantílico aleatorizado.</em>
</p>

<p align="center">
  <img src="figures/10_razoes_de_chances.png" width="620">
  <img src="figures/11_efeitos_na_probabilidade.png" width="620"><br>
  <em>Razões de chances com IC 95% e efeito médio de cada fator na probabilidade. Os traços mostram o mesmo modelo com ligação log-log: as conclusões não dependem da ligação.</em>
</p>

**Pressupostos verificados:**

* envelopes com 1,5–2,8% de pontos fora (abaixo do nominal);
* resíduo quantílico com o número de |r| > 3 esperado para uma N(0,1);
* nenhum |t<sub>Di</sub>| > 3 e VIF < 2;
* nenhum coeficiente muda de sinal ou de significância sem os 20 pontos mais influentes;
* as mesmas conclusões com as ligações probito e log-log.

---

## Parte B: quem vai inadimplir

| Modelo (avaliado no teste) | Parâmetros | BIC treino | AUC | KS | Brier |
|---|---:|---:|---:|---:|---:|
| Ingênuo (23 variáveis originais) | 24 | 19.876 | 0,739 | 0,409 | 0,143 |
| Stepwise BIC (logito) | 18 | 18.576 | 0,789 | 0,436 | 0,134 |
| Corrigido + stepwise BIC (logito) | 26 | 18.507 | 0,792 | 0,447 | 0,133 |
| Lasso (logito L1, CV) | 29 | – | 0,792 | 0,448 | 0,133 |
| **Preditivo: log-log + stepwise BIC** | 21 | 18.428 | 0,792 | 0,437 | 0,133 |
| **Explicativo da Parte A (reajustado no treino)** | 22 | **18.405** | **0,792** | 0,442 | **0,132** |

> **O modelo explicativo empata com o preditivo**: tem o menor BIC, a mesma AUC e o menor erro de Brier.
> **Explicar bem não custou poder preditivo.** Por isso, a recomendação é usar o modelo explicativo
> também como escore na operação. Cada decisão fica justificável por razões de chances validadas, e o
> log-log serve de *benchmark*.

Com o escore, os 10% de clientes mais arriscados têm **70% de inadimplência** (lift 3,1). Com um ponto
de corte escolhido por custo (5:1), o custo esperado fica **52% menor** que aprovar todos e **11% menor**
que com o modelo ingênuo.

<p align="center">
  <img src="figures/16_ganhos_por_faixa.png" width="820">
</p>

---

## Estrutura do repositório

```
Data_Binary/
├── notebooks/
│   └── analise_credito.ipynb     <- A ANÁLISE COMPLETA, executada, com narrativa (comece por aqui)
├── src/mlg_binario/              <- biblioteca Python reutilizável
│   ├── dados.py                  <- leitura, limpeza, engenharia de variáveis, interações, divisão treino/teste
│   ├── selecao.py                <- ajuste, AIC/BIC, TRV, TRV por termo, stepwise, VIF, RC condicionais, efeitos
│   ├── diagnostico.py            <- h_ii, resíduos (tS, tD, Williams, quantílico), Cook, envelopes, resíduos agrupados
│   ├── metricas.py               <- Hosmer-Lemeshow, pseudo-R², ROC/AUC, KS, matriz de confusão, ganhos
│   └── graficos.py               <- estilo visual dos gráficos
├── R/
│   ├── analise_credito.R         <- replicação em R (glm, step, drop1) e checagem contra o Python
│   ├── figuras/                  <- diagnóstico gerado pelo R
│   └── output/                   <- comparação de coeficientes Python x R
├── data/raw/                     <- dados originais da UCI (.xls)
├── figures/                      <- todos os gráficos do notebook (PNG)
├── results/                      <- tabelas exportadas (RC, TRV, perfis, efeitos, placar, ganhos...)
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

Ou abra `notebooks/analise_credito.ipynb` no Jupyter ou no VS Code e rode todas as células (cerca de 3
minutos). A semente fixa (2026) garante os mesmos números.

### R (replicação)

Execute depois do notebook, porque o script reutiliza a mesma divisão treino/teste:

```bash
Rscript -e 'install.packages(c("readxl", "pROC"))'
Rscript R/analise_credito.R
```

**Validação cruzada Python × R:**

| Verificação | Python (`statsmodels`) | R (`glm`, `step`, `drop1`) |
|---|---|---|
| [A] Termos do stepwise BIC, com e sem interações | 9 / 11 termos | os mesmos |
| [A] TRV das interações / `drop1` | QRV = 100,9 (2 gl) | 100,9 (2 gl), mesmo `drop1` |
| [A] Coeficientes do modelo explicativo | – | diferença máxima 1 × 10⁻⁹ |
| [B] Melhor ligação por AIC | log-log | log-log |
| [B] Termos do stepwise BIC (log-log) | 11 | os mesmos 11 |
| [B] AIC / BIC do modelo preditivo | 18.261,2 / 18.428,2 | 18.261,2 / 18.428,2 |
| [B] AUC no teste | 0,7919 | 0,7919 (`pROC`) |

---

## Como usar a biblioteca `mlg_binario`

```python
from mlg_binario import dados, selecao, diagnostico, metricas

d = dados.preparar_dados(dados.carregar_dados())

# Modelo explicativo: stepwise BIC + interações, ligação logito
sel = selecao.stepwise(d, "inadimplente", dados.CANDIDATAS_EXPLICATIVO + dados.INTERACOES_EXPLICATIVO,
                       direcao="ambos", criterio="BIC", ligacao="logito")
modelo = sel.ajuste
selecao.tabela_coeficientes(modelo)                      # estimativas, Wald, RC e IC 95%
selecao.trv_por_termo(d, "inadimplente", sel.termos)     # TRV de cada fator (como drop1 do R)
selecao.combinacao_linear(modelo, {"log_limite": 0.693, "grave_x_limite": 0.693})  # RC condicional

# Diagnóstico
r = diagnostico.residuos(modelo)                         # h, tS, tD, tG (Williams), quantílico, Cook
env = diagnostico.envelope(modelo, tipo="quantilico", meio_normal=False, m=100, metodo="paula")
diagnostico.grafico_envelope(env)
diagnostico.grafico_residuos_agrupados(diagnostico.residuos_agrupados(d["utilizacao"], r["y"], r["mu"]))

# Ajuste e interpretação na escala de probabilidade (qualquer ligação)
metricas.hosmer_lemeshow(d["inadimplente"], modelo.fittedvalues)
metricas.pseudo_r2(modelo)
selecao.efeitos_probabilidade(modelo, d, {"utilizacao": (0.5, "+50 p.p. de uso")},
                              preparar=dados.recalcular_interacoes)

# Modelo preditivo: outra ligação, avaliação em teste
treino, teste = dados.dividir_treino_teste(d)
pred = selecao.stepwise(treino, "inadimplente", dados.CANDIDATAS_CORRIGIDAS, criterio="BIC", ligacao="loglog").ajuste
metricas.resumo_preditivo(teste["inadimplente"], pred.predict(teste))   # AUC, Gini, KS, Brier
metricas.tabela_ganhos(teste["inadimplente"], pred.predict(teste))
```

---

## Metodologia e material do curso

| Etapa | Técnica | Onde está |
|---|---|---|
| Distribuição e ligação | Bernoulli; logito (canônica) para interpretar; probito, cauchit, cloglog e log-log comparados | Partes A7 e B2 |
| Estimação e testes | IRLS, Wald, razão de verossimilhanças (encaixados e por termo) | `selecao.teste_rv`, `selecao.trv_por_termo` |
| Forma de entrada das covariáveis | recodificação, log, razões, histórico categórico, indicador de fatura zerada | `dados.preparar_dados` |
| Multicolinearidade | correlação e VIF | `selecao.vif` |
| Seleção de modelos | AIC, BIC, HQC, AICc; forward, backward e stepwise (com marginalidade); lasso | `selecao.stepwise`, Partes A2 e B1 |
| Interações | sugeridas pelo diagnóstico e testadas por TRV; RC condicionais com IC por combinação linear | Partes A3, A4 e A7 |
| Pontos alavanca | h<sub>ii</sub> = diag(W<sup>½</sup>X(X'WX)<sup>-1</sup>X'W<sup>½</sup>) | `diagnostico.alavancagem` |
| Resíduos | Pearson estudentizado, deviance estudentizado, Williams, **quantílico aleatorizado** | `diagnostico.residuos` |
| Influência | Cook LD<sub>i</sub> ≈ h<sub>ii</sub>/(1−h<sub>ii</sub>)·t<sub>Si</sub>²; reajuste sem os influentes | `diagnostico.influencia_coeficientes` |
| Gráficos de probabilidade | normal e meio-normal com **envelope simulado** (Atkinson, Everitt, Paula) | `diagnostico.envelope` |
| Suposições | resíduos contra μ̂, contra preditoras presentes e ausentes e contra a ordem | `diagnostico.residuos_agrupados` |
| Medidas resumo | desvio, pseudo-R² (Cox-Snell, Nagelkerke) | `metricas.pseudo_r2` |
| Dados binários | Hosmer-Lemeshow (e em subamostras), matriz de confusão, sensibilidade, especificidade, F1, ROC/AUC | `metricas` |

### Correções feitas ao longo da análise

1. **Qualidade dos dados:** códigos não documentados de escolaridade e estado civil agrupados em "outros".
2. **Multicolinearidade:** as seis faturas (r até 0,95) foram trocadas por utilização e tendência da dívida.
3. **Forma de entrada:** situação de pagamento e histórico de atraso categóricos (o efeito satura); indicador de fatura zerada; pagamento médio.
4. **Interações (modelo explicativo):** atraso grave × limite e atraso grave × histórico, sugeridas pelos resíduos e confirmadas pelo TRV.
5. **Função de ligação (modelo preditivo):** log-log, escolhida pelo padrão dos resíduos contra μ̂ e pelo AIC.
6. **Princípio da marginalidade no stepwise.**
7. **Hosmer-Lemeshow para n grande:** também aplicado em subamostras (Paul, Pennell & Lemeshow, 2013).
8. **Ponto de corte:** escolhido por custo e pelo índice de Youden, não pelo 0,5 padrão.

---

## Limitações

* Os dados são de 2005 e de um único banco em Taiwan, com apenas 6 meses de histórico.
* Associação não é causalidade: "limite maior, risco menor" descreve clientes diferentes, não o efeito de aumentar o limite de alguém.
* A validação preditiva é aleatória (treino/teste), não temporal.
* Variáveis como sexo exigem avaliação de viés e de conformidade regulatória antes de qualquer uso real.

## Referências

* Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480. Dados: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (CC BY 4.0).
* Dunn, P. K., & Smyth, G. K. (1996). Randomized quantile residuals. *Journal of Computational and Graphical Statistics*, 5(3), 236–244.
* Atkinson, A. C. (1981). Two graphical displays for outlying and influential observations in regression. *Biometrika*, 68(1), 13–20.
* Paula, G. A. (2013). *Modelos de Regressão com Apoio Computacional*. IME-USP.
* Nagelkerke, N. J. D. (1991). A note on a general definition of the coefficient of determination. *Biometrika*, 78(3), 691–692.
* Hosmer, D. W., & Lemeshow, S. (1980). Goodness of fit tests for the multiple logistic regression model. *Communications in Statistics*, 9(10), 1043–1069.
* Paul, P., Pennell, M. L., & Lemeshow, S. (2013). Standardizing the power of the Hosmer-Lemeshow goodness of fit test in large data sets. *Statistics in Medicine*, 32(1), 67–80.

## Licença

Código sob a licença MIT do repositório (ver [`LICENSE`](LICENSE)). Os dados pertencem aos autores
originais e são redistribuídos conforme a licença CC BY 4.0 da UCI.
