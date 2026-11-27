"""mlg_binario: modelos lineares generalizados para resposta binária.

Ferramentas para ajuste, seleção (stepwise por AIC/BIC), diagnóstico
(resíduos, alavancagem, Cook, envelope simulado) e avaliação preditiva
(Hosmer-Lemeshow, pseudo-R², ROC/AUC, KS, tabela de ganhos).

Exemplo
-------
>>> from mlg_binario import dados, selecao, diagnostico, metricas
>>> d = dados.preparar_dados(dados.carregar_dados())
>>> treino, teste = dados.dividir_treino_teste(d)
>>> passo = selecao.stepwise(treino, "inadimplente", dados.CANDIDATAS, criterio="BIC")
>>> env = diagnostico.envelope(passo.ajuste, tipo="quantilico", meio_normal=False)
"""
from . import dados, diagnostico, graficos, metricas, selecao

__all__ = ["dados", "diagnostico", "graficos", "metricas", "selecao"]
__version__ = "1.0.0"
