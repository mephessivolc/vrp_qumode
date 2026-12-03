"""Figuras (PNG, 300 dpi). Paleta categórica fixa: azul, laranja, verde-água."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AZUL, LARANJA, AQUA = "#257de0", "#f47230", "#00b894"
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRADE,
    "grid.linewidth": 0.6, "legend.frameon": False,
})


def _salvar(fig, caminho: Path):
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def espectro_baixo(baixos_E: Sequence[float], baixos_viavel: Sequence[bool], C_otimo: float,
                   min_inviavel: float, titulo: str, caminho: Path):
    """Menores níveis de energia (configurações da base), viáveis x inviáveis,
    com C* e a menor energia inviável marcadas."""
    E = np.asarray(baixos_E)
    ok = np.asarray(baixos_viavel, dtype=bool)
    x = np.arange(1, E.size + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.scatter(x[ok], E[ok], s=14, color=AZUL, label="configuração viável", zorder=3)
    if (~ok).any():
        ax.scatter(x[~ok], E[~ok], s=14, color=LARANJA, label="configuração inviável", zorder=3)
    ax.axhline(C_otimo, color=TEXTO2, lw=1.0, ls="--")
    ax.annotate(f"C* = {C_otimo:.2f}", (x[-1], C_otimo), xytext=(0, 4),
                textcoords="offset points", ha="right", va="bottom", color=TEXTO, fontsize=9)
    if np.isfinite(min_inviavel):
        ax.axhline(min_inviavel, color=LARANJA, lw=1.0, ls=":")
        ax.annotate(f"menor energia inviável = {min_inviavel:.2f}", (x[-1], min_inviavel),
                    xytext=(0, 4), textcoords="offset points", ha="right", va="bottom",
                    color=TEXTO, fontsize=9)
    ax.set_xlabel("nível (ordem crescente de energia)")
    ax.set_ylabel("energia")
    ax.set_title(titulo, color=TEXTO, fontsize=10)
    ax.legend(loc="center right")
    _salvar(fig, caminho)


def dimensoes(C_lista: Sequence[int], caminho: Path):
    """Dimensão do espaço de estados por modelagem (escala log), em função de C."""
    C = np.asarray(C_lista, dtype=float)
    series = [
        ("Modelagem 1, one-hot ($C^2$ modos), cota $2^{C^2}$", 2.0 ** (C ** 2), AZUL),
        ("Modelagem 2, TSP por níveis: $C^{C}$", C ** C, LARANJA),
        ("Modelagem 3, VRP K = 2: $(2C)^{C}$", (2 * C) ** C, AQUA),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for nome, y, cor in series:
        ax.plot(C, y, color=cor, lw=2, marker="o", ms=5, label=nome)
    ax.set_yscale("log")
    ax.set_xticks(C)
    ax.set_xlabel("C (cidades, sem o depósito)")
    ax.set_ylabel("dimensão do espaço de estados")
    ax.legend(loc="upper left")
    _salvar(fig, caminho)


def prob_configuracoes(top: List[Dict], titulo: str, caminho: Path):
    """Configurações binárias mais prováveis do fundamental (modelagem 1).
    Cada item: {"rotulo": str, "P": float, "classe": "ótima" | "válida" | "inválida"}."""
    cores = {"ótima": AZUL, "válida": AQUA, "inválida": LARANJA}
    y = np.arange(len(top))[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(top) + 1.2))
    for yy, t in zip(y, top):
        ax.barh(yy, t["P"], color=cores[t["classe"]], height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([t["rotulo"] for t in top], fontsize=8)
    ax.set_xlabel("probabilidade no estado fundamental")
    for c, cor in cores.items():
        ax.barh([], [], color=cor, label=c)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title(titulo, color=TEXTO, fontsize=10)
    _salvar(fig, caminho)


def energia_vs_corte(cortes: Sequence[int], E0: Sequence[float], C_otimo: float,
                     titulo: str, caminho: Path):
    """Menor energia contra o corte (modelagem 1, efeito da truncagem)."""
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(cortes, E0, color=AZUL, lw=2, marker="o", ms=6, label="$E_0$ (truncado)")
    ax.axhline(C_otimo, color=TEXTO2, lw=1.0, ls="--")
    ax.annotate(f"C* = {C_otimo:.2f}", (cortes[-1], C_otimo), xytext=(0, 4),
                textcoords="offset points", ha="right", va="bottom", color=TEXTO, fontsize=9)
    ax.set_xticks(list(cortes))
    ax.set_xlabel("corte d (níveis por modo)")
    ax.set_ylabel("energia")
    ax.set_title(titulo, color=TEXTO, fontsize=10)
    ax.legend(loc="upper right")
    _salvar(fig, caminho)


def rota(coords: List[List[float]], rotas: Dict[int, List[int]], titulo: str, caminho: Path):
    """Instância no plano com as rotas decodificadas do estado fundamental."""
    xy = np.asarray(coords)
    cores = [AZUL, LARANJA, AQUA]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.grid(False)
    for idx, (k, r) in enumerate(sorted(rotas.items())):
        if not r:
            continue
        seq = [0] + list(r) + [0]
        cor = cores[idx % len(cores)]
        for u, v in zip(seq[:-1], seq[1:]):
            ax.annotate("", xy=xy[v], xytext=xy[u],
                        arrowprops=dict(arrowstyle="-|>", color=cor, lw=2, shrinkA=9, shrinkB=9))
        ax.plot([], [], color=cor, lw=2, label=f"veículo {k}: " + " → ".join(f"V{c}" for c in seq))
    ax.scatter(xy[1:, 0], xy[1:, 1], s=260, color="white", edgecolor=TEXTO2, lw=1.2, zorder=3)
    ax.scatter([xy[0, 0]], [xy[0, 1]], s=300, marker="s", color=TEXTO, zorder=3)
    for i, (x, y) in enumerate(xy):
        ax.text(x, y, f"{i}", ha="center", va="center", fontsize=8, zorder=4,
                color="white" if i == 0 else TEXTO)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(titulo, color=TEXTO, fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8)
    _salvar(fig, caminho)
