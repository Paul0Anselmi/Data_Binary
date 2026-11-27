"""Análise de diagnóstico para MLGs com resposta Bernoulli.

Implementa as medidas das Aulas 4 (partes 1 a 4) do curso:

* pontos alavanca: diagonal de H = W^{1/2} X (X'WX)^{-1} X' W^{1/2};
* resíduos de Pearson estudentizado (tS), deviance estudentizado (tD),
  Williams (tG) e quantílico aleatorizado (Dunn & Smyth, 1996);
* distância de Cook aproximada: LD_i ≈ h_ii / (1 - h_ii) * tS_i²;
* gráficos normal e meio-normal de probabilidade com envelope simulado
  (Atkinson, Everitt e Paula);
* gráfico de resíduos agrupados (útil em resposta binária, em que os
  gráficos de resíduos individuais formam duas "faixas").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def _componentes(ajuste):
    X = np.asarray(ajuste.model.exog)
    y = np.asarray(ajuste.model.endog)
    mu = np.asarray(ajuste.fittedvalues)
    link = ajuste.model.family.link
    eta = link(mu)
    dmu = link.inverse_deriv(eta)
    V = mu * (1 - mu)
    w = dmu**2 / V
    return X, y, mu, w, V


def alavancagem(ajuste) -> np.ndarray:
    """h_ii = w_i x_i' (X'WX)^{-1} x_i."""
    X, _, _, w, _ = _componentes(ajuste)
    C = np.asarray(ajuste.cov_params())
    return w * np.einsum("ij,jk,ik->i", X, C, X)


def residuo_quantilico(y, mu, rng=None) -> np.ndarray:
    """Resíduo quantílico aleatorizado para Bernoulli: Φ^{-1}(U(a_i, b_i)).

    a_i = F(y_i - 1; μ_i) e b_i = F(y_i; μ_i). Para y = 0: U(0, 1-μ);
    para y = 1: U(1-μ, 1).
    """
    rng = np.random.default_rng(rng)
    y, mu = np.asarray(y), np.asarray(mu)
    a = np.where(y == 1, 1 - mu, 0.0)
    b = np.where(y == 1, 1.0, 1 - mu)
    u = rng.uniform(a, b)
    u = np.clip(u, 1e-12, 1 - 1e-12)
    return stats.norm.ppf(u)


def residuos(ajuste, semente=2026) -> pd.DataFrame:
    """Tabela com alavancagem, resíduos e distância de Cook de cada observação."""
    X, y, mu, w, V = _componentes(ajuste)
    h = alavancagem(ajuste)
    pearson = (y - mu) / np.sqrt(V)
    dev = np.asarray(ajuste.resid_deviance)
    tS = pearson / np.sqrt(1 - h)
    tD = dev / np.sqrt(1 - h)
    tG = np.sign(y - mu) * np.sqrt((1 - h) * tD**2 + h * tS**2)
    rq = residuo_quantilico(y, mu, semente)
    cook = h / (1 - h) * tS**2
    return pd.DataFrame(
        {
            "y": y,
            "mu": mu,
            "h": h,
            "pearson": pearson,
            "deviance": dev,
            "tS": tS,
            "tD": tD,
            "tG": tG,
            "quantilico": rq,
            "cook": cook,
        }
    )


# --------------------------------------------------------------------------
# Gráficos de probabilidade e envelope simulado (Aula 4, parte 4)
# --------------------------------------------------------------------------

def quantis_normal(n: int) -> np.ndarray:
    i = np.arange(1, n + 1)
    return stats.norm.ppf((i - 3 / 8) / (n + 1 / 4))


def quantis_meio_normal(n: int) -> np.ndarray:
    i = np.arange(1, n + 1)
    return stats.norm.ppf((n + i + 1 / 2) / (2 * n + 9 / 8))


def _residuo_de(ajuste_sim, tipo, rng):
    r = residuos(ajuste_sim, semente=rng)
    return r[tipo].to_numpy()


def envelope(
    ajuste,
    tipo: str = "tD",
    meio_normal: bool = True,
    m: int = 100,
    metodo: str = "paula",
    semente: int = 2026,
) -> pd.DataFrame:
    """Envelope simulado.

    Passos (Atkinson, 1981): gera y* ~ Bernoulli(μ̂), reajusta o modelo com a
    mesma matriz X, calcula os resíduos, ordena-os e guarda os limites.

    metodo
        ``"atkinson"`` (mín/máx, recomenda m = 19), ``"everitt"`` (percentis 5
        e 95, m = 100) ou ``"paula"`` (média dos percentis 2-3 e 97-98, m = 100).
    """
    rng = np.random.default_rng(semente)
    X = np.asarray(ajuste.model.exog)
    familia = ajuste.model.family
    mu = np.asarray(ajuste.fittedvalues)
    obs = residuos(ajuste, semente=semente)[tipo].to_numpy()
    transf = np.abs if meio_normal else (lambda v: v)
    obs = np.sort(transf(obs))
    n = len(obs)
    sims = np.empty((n, m))
    j = 0
    while j < m:
        y_sim = rng.binomial(1, mu)
        try:
            fit = sm.GLM(y_sim, X, family=familia).fit()
        except Exception:  # separação perfeita ou não convergência
            continue
        sims[:, j] = np.sort(transf(_residuo_de(fit, tipo, rng)))
        j += 1
    if metodo == "atkinson":
        inf, sup = sims.min(axis=1), sims.max(axis=1)
    elif metodo == "everitt":
        inf, sup = np.percentile(sims, 5, axis=1), np.percentile(sims, 95, axis=1)
    else:
        inf = np.percentile(sims, [2, 3], axis=1).mean(axis=0)
        sup = np.percentile(sims, [97, 98], axis=1).mean(axis=0)
    teorico = quantis_meio_normal(n) if meio_normal else quantis_normal(n)
    out = pd.DataFrame(
        {"teorico": teorico, "observado": obs, "inf": inf, "mediana": np.median(sims, axis=1), "sup": sup}
    )
    out.attrs["prop_fora"] = float(np.mean((obs < inf) | (obs > sup)))
    out.attrs["tipo"], out.attrs["metodo"], out.attrs["m"] = tipo, metodo, m
    return out


def grafico_envelope(env: pd.DataFrame, ax=None, titulo: str | None = None, max_pontos: int = 4000):
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    idx = np.unique(np.linspace(0, len(env) - 1, min(max_pontos, len(env))).astype(int))
    e = env.iloc[idx]
    ax.scatter(e["teorico"], e["observado"], s=6, color="#1f4e79", alpha=0.6, label="resíduos")
    ax.plot(e["teorico"], e["inf"], color="#888", lw=1)
    ax.plot(e["teorico"], e["sup"], color="#888", lw=1, label="envelope")
    ax.plot(e["teorico"], e["mediana"], color="#c0392b", lw=1, ls="--", label="mediana simulada")
    eixo = "meio-normal" if e["teorico"].min() >= 0 else "normal"
    ax.set_xlabel(f"quantis teóricos ({eixo})")
    ax.set_ylabel(f"{'|' if eixo == 'meio-normal' else ''}{env.attrs.get('tipo', '')}{'|' if eixo == 'meio-normal' else ''} ordenado")
    pf = env.attrs.get("prop_fora", np.nan)
    ax.set_title(titulo or f"Envelope ({env.attrs.get('metodo')}) - {100 * pf:.1f}% fora")
    ax.legend(frameon=False, fontsize=8)
    return ax


def residuos_agrupados(x, y, mu, n_grupos: int = 20) -> pd.DataFrame:
    """Resíduo médio (y - μ̂) por grupo de x, com banda de ±2 erros padrão.

    Em resposta binária o resíduo individual só assume dois valores para cada
    μ̂; agrupar observações com x parecido torna visível qualquer padrão
    sistemático (curvatura, ligação errada).
    """
    df = pd.DataFrame({"x": np.asarray(x, float), "r": np.asarray(y) - np.asarray(mu), "mu": np.asarray(mu)})
    df["g"] = pd.qcut(df["x"].rank(method="first"), n_grupos, labels=False)
    g = df.groupby("g").agg(x=("x", "mean"), r=("r", "mean"), v=("mu", lambda m: np.mean(m * (1 - m))), n=("r", "size"))
    g["lim"] = 2 * np.sqrt(g["v"] / g["n"])
    return g.reset_index(drop=True)


def grafico_residuos_agrupados(tab: pd.DataFrame, ax=None, xlabel: str = "", titulo: str = ""):
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    ax.plot(tab["x"], tab["lim"], color="#888", lw=1)
    ax.plot(tab["x"], -tab["lim"], color="#888", lw=1)
    ax.axhline(0, color="#444", lw=0.8)
    fora = tab["r"].abs() > tab["lim"]
    ax.scatter(tab["x"][~fora], tab["r"][~fora], color="#1f4e79", s=18)
    ax.scatter(tab["x"][fora], tab["r"][fora], color="#c0392b", s=22)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("resíduo médio (y - μ̂)")
    ax.set_title(titulo)
    return ax


def influencia_coeficientes(dados, resposta, termos, indices_remover, ligacao="logito") -> pd.DataFrame:
    """Reajusta o modelo sem as observações indicadas e compara os coeficientes."""
    from .selecao import ajustar

    completo = ajustar(dados, resposta, termos, ligacao)
    sem = ajustar(dados.drop(index=indices_remover), resposta, termos, ligacao)
    tab = pd.DataFrame(
        {
            "com_todos": completo.params,
            "sem_influentes": sem.params,
            "p_com": completo.pvalues,
            "p_sem": sem.pvalues,
        }
    )
    tab["variacao_%"] = 100 * (tab["sem_influentes"] - tab["com_todos"]) / tab["com_todos"].abs()
    tab["muda_significancia"] = (tab["p_com"] < 0.05) != (tab["p_sem"] < 0.05)
    return tab
