"""Leitura, limpeza e engenharia de variáveis do banco *Default of Credit Card Clients*.

Fonte: Yeh, I. C. & Lien, C. H. (2009). UCI Machine Learning Repository,
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

O banco tem 30.000 clientes de cartão de crédito de um banco de Taiwan
(abril a setembro de 2005) e a resposta binária indica se o cliente ficou
inadimplente no mês seguinte (outubro de 2005).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[2]
CAMINHO_PADRAO = RAIZ / "data" / "raw" / "default_credit_card_clients.xls"

#: Meses a que se referem os índices das colunas originais (PAY_0 = setembro).
MESES = ["set", "ago", "jul", "jun", "mai", "abr"]

#: Variáveis originais (numéricas) usadas no "modelo ingênuo".
VARIAVEIS_ORIGINAIS = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + ["PAY_0"] + [f"PAY_{k}" for k in range(2, 7)]
    + [f"BILL_AMT{k}" for k in range(1, 7)]
    + [f"PAY_AMT{k}" for k in range(1, 7)]
)

#: Candidatas ao stepwise depois da engenharia de variáveis.
CANDIDATAS = (
    ["log_limite", "sexo", "escolaridade", "estado_civil", "idade10", "status_set"]
    + [f"atraso_{m}" for m in MESES[1:]]
    + ["utilizacao", "tend_fatura"]
    + [f"log_pag_{m}" for m in MESES]
)

#: Candidatas após a correção sugerida pela análise de resíduos: os meses de
#: atraso entram como contagem categórica e é permitida a interação entre a
#: situação atual e o limite de crédito.
CANDIDATAS_CORRIGIDAS = (
    ["log_limite", "sexo", "escolaridade", "estado_civil", "idade10", "status_set", "meses_atraso"]
    + ["utilizacao", "tend_fatura"]
    + [f"log_pag_{m}" for m in MESES]
    + ["status_set:log_limite"]
)

#: Candidatas do modelo EXPLICATIVO (efeitos principais). Os pagamentos mensais
#: são resumidos no pagamento médio para facilitar a interpretação.
CANDIDATAS_EXPLICATIVO = [
    "log_limite", "sexo", "escolaridade", "estado_civil", "idade10", "status_set", "meses_atraso",
    "utilizacao", "sem_fatura", "tend_fatura", "log_pag_medio",
]

#: Interações sugeridas pela análise de resíduos do modelo explicativo.
INTERACOES_EXPLICATIVO = ["grave_x_limite", "grave_x_historico"]

DESCRICAO = {
    "inadimplente": "1 = inadimplente em out/2005 (resposta)",
    "log_limite": "log(limite / 140 mil NT$): 0 = limite mediano",
    "sexo": "feminino (ref.) / masculino",
    "escolaridade": "pós-graduação (ref.) / universitário / ensino médio / outros",
    "estado_civil": "casado (ref.) / solteiro / outros",
    "idade10": "(idade - 35) / 10, ou seja, décadas a partir de 35 anos",
    "status_set": "situação de pagamento em set/2005 (ref. = rotativo)",
    "atraso_ago..atraso_abr": "meses de atraso em cada mês de ago a abr (0 se em dia)",
    "meses_atraso": "nº de meses (ago a abr) com atraso: 0, 1, 2, 3, 4_5",
    "utilizacao": "fatura de set / limite (proporção do limite usada)",
    "tend_fatura": "(fatura set - fatura abr) / limite: crescimento da dívida",
    "log_pag_set..log_pag_abr": "log(1 + valor pago em cada mês, NT$)",
    "log_pag_medio": "log(1 + pagamento médio mensal de abr a set, NT$)",
    "sem_fatura": "1 se a fatura de set é zero ou credora (sem dívida no cartão)",
    "atraso_grave": "1 se está com 2+ meses de atraso em set/2005",
    "grave_x_limite": "atraso_grave × log_limite (interação)",
    "grave_x_historico": "atraso_grave × (teve atraso entre abr e ago) (interação)",
}


def carregar_dados(caminho: str | Path | None = None) -> pd.DataFrame:
    """Lê o arquivo .xls original da UCI e renomeia a resposta para ``y``."""
    caminho = Path(caminho) if caminho else CAMINHO_PADRAO
    bruto = pd.read_excel(caminho, header=1)
    return bruto.rename(columns={"default payment next month": "y"})


def _categoria(valores, mapa, ordem):
    return pd.Categorical(pd.Series(valores).map(mapa).fillna(ordem[-1]), categories=ordem)


def preparar_dados(bruto: pd.DataFrame) -> pd.DataFrame:
    """Aplica a limpeza e cria as variáveis usadas na modelagem.

    Correções de qualidade dos dados (documentadas no relatório):

    * ``EDUCATION`` tem códigos fora do dicionário (0, 5, 6) que são agrupados
      com o código 4 ("outros").
    * ``MARRIAGE`` tem o código 0, sem documentação, agrupado com 3 ("outros").
    * ``PAY_*`` usa -2 (sem uso), -1 (pago integralmente), 0 (rotativo / pagou
      o mínimo) e 1..9 (meses de atraso). Para setembro guardamos a situação
      como categoria; para os meses anteriores usamos o número de meses de
      atraso (valores negativos viram 0).
    * As faturas (``BILL_AMT*``) são quase colineares (r entre 0,80 e 0,95);
      por isso são substituídas por duas razões: utilização do limite e
      tendência da fatura.
    """
    d = pd.DataFrame(index=bruto.index)
    d["id"] = bruto["ID"].astype(int)
    d["inadimplente"] = bruto["y"].astype(int)

    d["limite"] = bruto["LIMIT_BAL"] / 1000
    # Centrado na mediana (140 mil NT$): log_limite = 0 é o cliente com limite típico.
    d["log_limite"] = np.log(d["limite"] / 140)
    d["sexo"] = _categoria(bruto["SEX"], {2: "feminino", 1: "masculino"}, ["feminino", "masculino"])
    d["escolaridade"] = _categoria(
        bruto["EDUCATION"],
        {1: "pos_graduacao", 2: "universitario", 3: "ensino_medio"},
        ["pos_graduacao", "universitario", "ensino_medio", "outros"],
    )
    d["estado_civil"] = _categoria(
        bruto["MARRIAGE"], {1: "casado", 2: "solteiro"}, ["casado", "solteiro", "outros"]
    )
    d["idade"] = bruto["AGE"].astype(float)
    d["idade10"] = (d["idade"] - 35) / 10

    status = bruto["PAY_0"].clip(upper=3)
    d["status_set"] = _categoria(
        status,
        {0: "rotativo", -2: "sem_uso", -1: "pago_integral", 1: "atraso_1m", 2: "atraso_2m", 3: "atraso_3m_mais"},
        ["rotativo", "sem_uso", "pago_integral", "atraso_1m", "atraso_2m", "atraso_3m_mais"],
    )
    for k, mes in zip(range(2, 7), MESES[1:]):
        d[f"atraso_{mes}"] = bruto[f"PAY_{k}"].clip(lower=0).astype(float)
    n_meses = sum((d[f"atraso_{m}"] > 0).astype(int) for m in MESES[1:]).clip(upper=4)
    d["meses_atraso"] = pd.Categorical(
        n_meses.map({0: "0", 1: "1", 2: "2", 3: "3", 4: "4_5"}), categories=["0", "1", "2", "3", "4_5"]
    )

    lim = bruto["LIMIT_BAL"]
    d["utilizacao"] = (bruto["BILL_AMT1"] / lim).clip(-0.5, 2.0)
    d["tend_fatura"] = ((bruto["BILL_AMT1"] - bruto["BILL_AMT6"]) / lim).clip(-2.0, 2.0)
    d["fatura_set"] = bruto["BILL_AMT1"].astype(float)
    # Massa de clientes com fatura zerada ou credora: a utilização vale ~0 por
    # um motivo diferente (não há dívida), então ganha um indicador próprio.
    d["sem_fatura"] = (bruto["BILL_AMT1"] <= 0).astype(float)
    for k, mes in zip(range(1, 7), MESES):
        d[f"log_pag_{mes}"] = np.log1p(bruto[f"PAY_AMT{k}"].clip(lower=0))
    pag = bruto[[f"PAY_AMT{k}" for k in range(1, 7)]].clip(lower=0)
    d["log_pag_medio"] = np.log1p(pag.mean(axis=1))

    d = recalcular_interacoes(d)

    # Mantém as variáveis originais para o modelo "ingênuo" de comparação.
    for c in VARIAVEIS_ORIGINAIS:
        d[c] = bruto[c].astype(float)
    return d


def recalcular_interacoes(d: pd.DataFrame) -> pd.DataFrame:
    """(Re)calcula o indicador de atraso grave e as interações do modelo explicativo.

    Deve ser chamada sempre que ``status_set``, ``log_limite`` ou ``meses_atraso``
    forem alterados (por exemplo, em cenários contrafactuais).
    """
    d = d.copy()
    d["atraso_grave"] = d["status_set"].isin(["atraso_2m", "atraso_3m_mais"]).astype(float)
    d["grave_x_limite"] = d["atraso_grave"] * d["log_limite"]
    d["grave_x_historico"] = d["atraso_grave"] * (d["meses_atraso"].astype(str) != "0").astype(float)
    return d


def dividir_treino_teste(d: pd.DataFrame, prop_teste: float = 0.3, semente: int = 2026):
    """Divisão estratificada pela resposta (mesma taxa de inadimplência nos dois)."""
    treino, teste = train_test_split(
        d, test_size=prop_teste, stratify=d["inadimplente"], random_state=semente
    )
    return treino.reset_index(drop=True), teste.reset_index(drop=True)
