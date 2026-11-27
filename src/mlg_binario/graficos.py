"""Estilo visual comum a todos os gráficos do projeto (matplotlib)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

AZUL = "#2a78d6"      # série 1: adimplentes / modelo final
LARANJA = "#eb6834"   # série 2: inadimplentes / modelo de comparação
VERDE_AGUA = "#1baf7a"  # série 3
CINZA = "#8a8984"
TEXTO = "#0b0b0b"
TEXTO_2 = "#52514e"
FUNDO = "#fcfcfb"

PASTA_FIGURAS = Path(__file__).resolve().parents[2] / "figures"


def estilo():
    mpl.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "savefig.facecolor": FUNDO,
            "axes.edgecolor": "#c9c8c2",
            "axes.labelcolor": TEXTO_2,
            "axes.titlecolor": TEXTO,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e5e0",
            "grid.linewidth": 0.6,
            "xtick.color": TEXTO_2,
            "ytick.color": TEXTO_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "lines.linewidth": 2,
            "font.family": "DejaVu Sans",
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
        }
    )


def salvar(fig, nome: str):
    PASTA_FIGURAS.mkdir(exist_ok=True)
    fig.savefig(PASTA_FIGURAS / nome)
    return PASTA_FIGURAS / nome
