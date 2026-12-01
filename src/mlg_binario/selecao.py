"""Ajuste de MLGs binários, critérios de informação, testes e seleção stepwise.

Segue a Aula 5 (Seleção de modelos): AIC, BIC, HQC, AICc, teste da razão de
verossimilhanças (TRV) e as variações forward, backward e stepwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

LIGACOES = {
    "logito": sm.families.links.Logit,
    "probito": sm.families.links.Probit,
    "cloglog": sm.families.links.CLogLog,
    "loglog": sm.families.links.LogLog,
    "cauchit": sm.families.links.Cauchy,
}


def familia_binomial(ligacao: str = "logito"):
    return sm.families.Binomial(link=LIGACOES[ligacao]())


def formula(resposta: str, termos) -> str:
    termos = list(termos)
    return f"{resposta} ~ " + (" + ".join(termos) if termos else "1")


def ajustar(dados: pd.DataFrame, resposta: str, termos, ligacao: str = "logito"):
    """Ajusta um MLG binomial (Bernoulli) via IRLS com a ligação escolhida."""
    return smf.glm(formula(resposta, termos), data=dados, family=familia_binomial(ligacao)).fit()


def n_parametros(ajuste) -> int:
    return int(ajuste.df_model + 1)


def criterios(ajuste) -> dict:
    """AIC, BIC, HQC e AICc calculados a partir da log-verossimilhança."""
    n, k, ll = ajuste.nobs, n_parametros(ajuste), ajuste.llf
    return {
        "k": k,
        "logLik": ll,
        "desvio": ajuste.deviance,
        "AIC": -2 * ll + 2 * k,
        "BIC": -2 * ll + k * np.log(n),
        "HQC": -2 * ll + 2 * k * np.log(np.log(n)),
        "AICc": -2 * ll + 2 * k * n / (n - k - 1),
    }


def valor_criterio(ajuste, criterio: str = "AIC") -> float:
    return criterios(ajuste)[criterio]


def teste_rv(reduzido, completo) -> dict:
    """Teste da razão de verossimilhanças para modelos encaixados."""
    q = 2 * (completo.llf - reduzido.llf)
    gl = n_parametros(completo) - n_parametros(reduzido)
    return {"QRV": q, "gl": gl, "p_valor": stats.chi2.sf(q, gl)}


@dataclass
class ResultadoStepwise:
    termos: list
    ajuste: object
    historico: pd.DataFrame = field(repr=False)


def stepwise(
    dados: pd.DataFrame,
    resposta: str,
    candidatas,
    direcao: str = "ambos",
    criterio: str = "AIC",
    inicial=None,
    ligacao: str = "logito",
    verbose: bool = False,
) -> ResultadoStepwise:
    """Seleção automática de variáveis por AIC/BIC (como ``step()`` do R).

    Parâmetros
    ----------
    direcao : ``"forward"``, ``"backward"`` ou ``"ambos"`` (forward stepwise /
        backward stepwise: a cada passo testa entradas **e** saídas).
    criterio : ``"AIC"``, ``"BIC"``, ``"HQC"`` ou ``"AICc"``.
    inicial : termos do modelo de partida. Por padrão, vazio para forward e
        todas as candidatas para backward/ambos.
    """
    candidatas = list(candidatas)
    if inicial is None:
        inicial = [] if direcao == "forward" else list(candidatas)
    atuais = list(inicial)
    cache: dict = {}

    def avaliar(termos):
        chave = tuple(sorted(termos))
        if chave not in cache:
            fit = ajustar(dados, resposta, termos, ligacao)
            cache[chave] = (valor_criterio(fit, criterio), fit)
        return cache[chave]

    melhor_valor, melhor_fit = avaliar(atuais)
    historico = [{"passo": 0, "acao": "inicio", "termo": "", criterio: melhor_valor, "n_termos": len(atuais)}]
    passo = 0
    while True:
        passo += 1
        opcoes = []
        if direcao in ("backward", "ambos"):
            for t in atuais:
                # Princípio da marginalidade: não remove efeito principal presente em interação.
                if any(t in x.split(":") for x in atuais if ":" in x and x != t):
                    continue
                opcoes.append(("remove", t, [x for x in atuais if x != t]))
        if direcao in ("forward", "ambos"):
            for t in candidatas:
                if t in atuais:
                    continue
                # Interação só entra se os efeitos principais já estão no modelo.
                if ":" in t and not all(c in atuais for c in t.split(":")):
                    continue
                opcoes.append(("inclui", t, atuais + [t]))
        if not opcoes:
            break
        avaliados = [(avaliar(termos)[0], acao, t, termos) for acao, t, termos in opcoes]
        valor, acao, termo, termos = min(avaliados, key=lambda x: x[0])
        if valor >= melhor_valor - 1e-8:
            break
        atuais, melhor_valor = termos, valor
        melhor_fit = avaliar(atuais)[1]
        historico.append({"passo": passo, "acao": acao, "termo": termo, criterio: valor, "n_termos": len(atuais)})
        if verbose:
            print(f"passo {passo}: {acao} {termo} -> {criterio} = {valor:.2f}")
    return ResultadoStepwise(atuais, melhor_fit, pd.DataFrame(historico))


def tabela_coeficientes(ajuste, razao_chances: bool = True, nivel: float = 0.95) -> pd.DataFrame:
    """Estimativas, erro padrão, teste de Wald e (opcionalmente) razões de chances."""
    ic = ajuste.conf_int(alpha=1 - nivel)
    tab = pd.DataFrame(
        {
            "estimativa": ajuste.params,
            "erro_padrao": ajuste.bse,
            "z_Wald": ajuste.tvalues,
            "p_valor": ajuste.pvalues,
        }
    )
    if razao_chances:
        tab["RC"] = np.exp(ajuste.params)
        tab["RC_IC_inf"] = np.exp(ic[0])
        tab["RC_IC_sup"] = np.exp(ic[1])
    return tab


def vif(dados: pd.DataFrame, colunas) -> pd.Series:
    """Fator de inflação da variância (VIF) para variáveis numéricas."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X = sm.add_constant(dados[list(colunas)].astype(float))
    return pd.Series(
        [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])], index=list(colunas), name="VIF"
    )


def efeitos_probabilidade(ajuste, dados: pd.DataFrame, variacoes: dict | None = None, preparar=None) -> pd.DataFrame:
    """Efeito médio de cada variável na probabilidade prevista (em pontos percentuais).

    Vale para qualquer função de ligação (útil quando os coeficientes não são
    razões de chances, como no probito ou na log-log). Para cada variável,
    compara a probabilidade média prevista em dois cenários contrafactuais,
    mantendo todas as outras variáveis de cada cliente como estão:

    * categórica: todos no nível ``k`` contra todos no nível de referência;
    * numérica: valor observado + ``delta`` contra valor observado.

    ``variacoes`` mapeia variável numérica -> (delta, rótulo). ``preparar`` é uma
    função aplicada a cada cenário antes de prever (ex.: recalcular interações
    que dependem da variável alterada, como ``dados.recalcular_interacoes``).
    """
    variacoes = variacoes or {}
    preparar = preparar or (lambda df: df)
    prever = lambda df: ajuste.predict(preparar(df)).mean()
    linhas = []
    nomes = []
    for termo in ajuste.model.formula.split("~")[1].split("+"):
        for parte in termo.split(":"):
            if parte.strip() not in nomes:
                nomes.append(parte.strip())
    for var in nomes:
        if var not in dados.columns:
            continue
        col = dados[var]
        if isinstance(col.dtype, pd.CategoricalDtype):
            ref = col.cat.categories[0]
            base = prever(dados.assign(**{var: pd.Categorical([ref] * len(dados), categories=col.cat.categories)}))
            for nivel in col.cat.categories[1:]:
                alt = prever(dados.assign(**{var: pd.Categorical([nivel] * len(dados), categories=col.cat.categories)}))
                linhas.append({"variável": var, "comparação": f"{nivel} vs {ref}", "efeito_pp": 100 * (alt - base)})
        elif var in variacoes:
            delta, rotulo = variacoes[var]
            base = prever(dados)
            alt = prever(dados.assign(**{var: col + delta}))
            linhas.append({"variável": var, "comparação": rotulo, "efeito_pp": 100 * (alt - base)})
    return pd.DataFrame(linhas)


def trv_por_termo(dados: pd.DataFrame, resposta: str, termos, ligacao: str = "logito") -> pd.DataFrame:
    """Teste da razão de verossimilhanças para retirar cada termo (como ``drop1(..., test="Chisq")`` no R).

    Para um fator com vários níveis, testa todos os seus coeficientes de uma vez,
    o que o teste de Wald coeficiente a coeficiente não faz.
    """
    termos = list(termos)
    completo = ajustar(dados, resposta, termos, ligacao)
    linhas = []
    for t in termos:
        red = ajustar(dados, resposta, [x for x in termos if x != t], ligacao)
        r = teste_rv(red, completo)
        linhas.append({"termo": t, "gl": r["gl"], "QRV": r["QRV"], "p_valor": r["p_valor"],
                       "ΔAIC ao retirar": valor_criterio(red, "AIC") - valor_criterio(completo, "AIC")})
    return pd.DataFrame(linhas).set_index("termo").sort_values("QRV", ascending=False)


def combinacao_linear(ajuste, pesos: dict, nivel: float = 0.95, exponenciar: bool = True) -> dict:
    """Estimativa e IC de uma combinação linear c'β (ex.: efeito condicional numa interação).

    ``pesos`` mapeia nome do coeficiente -> peso. Com ``exponenciar=True``
    devolve a razão de chances exp(c'β) e seu IC.
    """
    nomes = list(ajuste.params.index)
    c = np.array([pesos.get(n, 0.0) for n in nomes])
    est = float(c @ ajuste.params.values)
    ep = float(np.sqrt(c @ np.asarray(ajuste.cov_params()) @ c))
    z = stats.norm.ppf(0.5 + nivel / 2)
    out = {"estimativa": est, "erro_padrao": ep, "p_valor": float(2 * stats.norm.sf(abs(est / ep)))}
    if exponenciar:
        out.update({"RC": np.exp(est), "RC_IC_inf": np.exp(est - z * ep), "RC_IC_sup": np.exp(est + z * ep)})
    return out
