"""Qualidade de ajuste e poder preditivo para modelos de resposta binária.

* Aula 6: pseudo-R² de Cox & Snell e de Nagelkerke.
* Aula 9: teste de Hosmer-Lemeshow, matriz de confusão, sensibilidade,
  especificidade, acurácia, F1 e área sob a curva ROC.
* Métricas usuais em crédito: KS, Gini e tabela de ganhos por decil.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


def hosmer_lemeshow(y, mu, g: int = 10) -> dict:
    """Q_HL = Σ (O_j - n_j μ̄_j)² / [n_j μ̄_j (1 - μ̄_j)] ~ χ²(g - 2)."""
    df = pd.DataFrame({"y": np.asarray(y), "mu": np.asarray(mu)})
    df["grupo"] = pd.qcut(df["mu"].rank(method="first"), g, labels=False)
    t = df.groupby("grupo").agg(n=("y", "size"), O=("y", "sum"), mu=("mu", "mean"))
    t["E"] = t["n"] * t["mu"]
    q = float((((t["O"] - t["E"]) ** 2) / (t["n"] * t["mu"] * (1 - t["mu"]))).sum())
    return {"Q_HL": q, "gl": g - 2, "p_valor": float(stats.chi2.sf(q, g - 2)), "tabela": t}


def hosmer_lemeshow_subamostras(y, mu, tamanho: int = 2000, repeticoes: int = 200, g: int = 10, semente: int = 2026) -> dict:
    """Correção para grandes amostras: aplica o teste de HL em subamostras.

    Com n muito grande o teste de HL rejeita desvios minúsculos, sem
    relevância prática (Paul, Pennell & Lemeshow, 2013, *Statistics in
    Medicine* 32:67-80). Repetir o teste em subamostras de tamanho moderado
    mostra se o desvio de calibração é detectável numa escala usual.
    """
    rng = np.random.default_rng(semente)
    y, mu = np.asarray(y), np.asarray(mu)
    p = np.array(
        [hosmer_lemeshow(y[i], mu[i], g)["p_valor"] for i in (rng.choice(len(y), tamanho, replace=False) for _ in range(repeticoes))]
    )
    return {"tamanho": tamanho, "repeticoes": repeticoes, "prop_rejeicao_5%": float(np.mean(p < 0.05)), "p_mediano": float(np.median(p))}


def pseudo_r2(ajuste) -> dict:
    n = ajuste.nobs
    l1, l0 = ajuste.llf, ajuste.llnull
    cs = 1 - np.exp(-2 / n * (l1 - l0))
    max_cs = 1 - np.exp(2 / n * l0)
    return {"R2_CoxSnell": cs, "R2_max": max_cs, "R2_Nagelkerke": cs / max_cs, "R2_McFadden": 1 - l1 / l0}


def matriz_confusao(y, prob, corte: float = 0.5) -> pd.DataFrame:
    y = np.asarray(y)
    pred = (np.asarray(prob) >= corte).astype(int)
    m = pd.crosstab(pd.Series(pred, name="predito"), pd.Series(y, name="observado"))
    return m.reindex(index=[0, 1], columns=[0, 1], fill_value=0)


def medidas_classificacao(y, prob, corte: float = 0.5) -> dict:
    m = matriz_confusao(y, prob, corte)
    VN, FN, FP, VP = m.loc[0, 0], m.loc[0, 1], m.loc[1, 0], m.loc[1, 1]
    s = VP / (VP + FN) if VP + FN else np.nan
    e = VN / (VN + FP) if VN + FP else np.nan
    p = VP / (VP + FP) if VP + FP else np.nan
    return {
        "corte": corte,
        "sensibilidade": s,
        "especificidade": e,
        "precisao": p,
        "acuracia": (VP + VN) / m.values.sum(),
        "F1": 2 * s * p / (s + p) if (s + p) else np.nan,
    }


def auc(y, prob) -> float:
    return float(roc_auc_score(y, prob))


def ks(y, prob) -> float:
    """Estatística de Kolmogorov-Smirnov entre as distribuições de escore de bons e maus."""
    fpr, tpr, _ = roc_curve(y, prob)
    return float(np.max(tpr - fpr))


def resumo_preditivo(y, prob) -> dict:
    a = auc(y, prob)
    return {"AUC": a, "Gini": 2 * a - 1, "KS": ks(y, prob), "Brier": float(np.mean((np.asarray(y) - prob) ** 2))}


def corte_youden(y, prob) -> float:
    fpr, tpr, cortes = roc_curve(y, prob)
    return float(cortes[np.argmax(tpr - fpr)])


def corte_custo(custo_fn: float, custo_fp: float) -> float:
    """Corte que minimiza o custo esperado: classifica como mau se p > c_FP / (c_FP + c_FN)."""
    return custo_fp / (custo_fp + custo_fn)


def tabela_ganhos(y, prob, n_faixas: int = 10) -> pd.DataFrame:
    """Faixas de risco (decil 1 = maior risco) com taxa de inadimplência, captura e lift."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(prob)})
    df["faixa"] = pd.qcut(df["p"].rank(method="first", ascending=False), n_faixas, labels=range(1, n_faixas + 1))
    t = df.groupby("faixa", observed=True).agg(
        clientes=("y", "size"), inadimplentes=("y", "sum"), p_min=("p", "min"), p_max=("p", "max"), p_medio=("p", "mean")
    )
    t["taxa_inad"] = t["inadimplentes"] / t["clientes"]
    t["captura_acum"] = t["inadimplentes"].cumsum() / t["inadimplentes"].sum()
    t["pop_acum"] = t["clientes"].cumsum() / t["clientes"].sum()
    t["lift"] = t["taxa_inad"] / df["y"].mean()
    return t


def calibracao(y, prob, n_faixas: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(prob)})
    df["g"] = pd.qcut(df["p"].rank(method="first"), n_faixas, labels=False)
    return df.groupby("g").agg(p_previsto=("p", "mean"), taxa_observada=("y", "mean"), n=("y", "size"))
