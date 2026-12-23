"""
fig_espectro_fase1.py — regera as figuras espectro_<caso>.png da Fase 1
(Modelagens 2 e 3) a partir dos JSON já gravados, sem refazer a diagonalização.

Mudanças em relação à figura original:
  * o rótulo de z* fica ABAIXO da linha tracejada, no canto esquerdo, longe dos
    pontos (que estão todos acima de z*);
  * o rótulo da menor energia inviável fica abaixo da sua linha, dentro do
    gráfico, sem encostar no título;
  * números com vírgula decimal e z* no lugar de C*.

Script independente (como grafico_energia_cutoff.py): não é chamado pelo
exp_run.py e passa pelo PathManager. Lê  <pasta>/runs/C*_K*.json  e grava
<pasta>/figures/espectro_<caso>.png  (sobrescreve a figura antiga).

Uso:  python fig_espectro_fase1.py          (as duas modelagens, todos os casos)
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from path import PathManager

plt.switch_backend("Agg")

PASTAS = {2: "fase1_modelo2_tsp_fock", 3: "fase1_modelo3_vrp_fock"}
AZUL, LARANJA, CINZA = "#2a7de1", "#f07c32", "#555555"


def _virgula(x, casas=2):
    return f"{x:.{casas}f}".replace(".", ",")


def _titulo(js):
    m, C, K, corte = js["modelagem"], js["C"], js["K"], js["corte"]
    problema = "TSP" if K == 1 else f"VRP K = {K}"
    return f"M{m} — {problema}, C = {C}, corte {corte}"


def figura_espectro(js, destino):
    var = js["varredura"]
    E = np.asarray(var["baixos_E"], dtype=float)
    viavel = np.asarray(var["baixos_viavel"], dtype=bool)
    niveis = np.arange(len(E))
    z_ast = float(js["forca_bruta"]["C_otimo"])
    e_inv = var.get("min_inviavel")

    fig, ax = plt.subplots(figsize=(8, 5))
    if viavel.any():
        ax.scatter(niveis[viavel], E[viavel], s=14, color=AZUL, zorder=3,
                   label="configuração viável")
    if (~viavel).any():
        ax.scatter(niveis[~viavel], E[~viavel], s=14, color=LARANJA, marker="x",
                   zorder=3, label="configuração inviável")

    # z*: linha tracejada e rótulo ABAIXO dela, no canto esquerdo
    ax.axhline(z_ast, ls="--", lw=1.2, color=CINZA, zorder=2)
    ax.annotate(f"$z^\\ast$ = {_virgula(z_ast)}", xy=(0.01, z_ast),
                xycoords=("axes fraction", "data"), xytext=(0, -4),
                textcoords="offset points", ha="left", va="top", fontsize=10)

    # menor energia inviável (pode estar fora dos 500 níveis listados)
    topo = E.max()
    if e_inv is not None:
        e_inv = float(e_inv)
        ax.axhline(e_inv, ls=":", lw=1.4, color=LARANJA, zorder=2)
        ax.annotate(f"menor energia inviável = {_virgula(e_inv)}", xy=(0.99, e_inv),
                    xycoords=("axes fraction", "data"), xytext=(0, -4),
                    textcoords="offset points", ha="right", va="top", fontsize=10)
        topo = max(topo, e_inv)

    # margem embaixo para o rótulo de z* e em cima para a linha inviável
    faixa = topo - z_ast
    ax.set_ylim(z_ast - 0.10 * faixa, topo + 0.05 * faixa)
    ax.set_xlabel("nível (ordem crescente de energia)")
    ax.set_ylabel("energia")
    ax.set_title(_titulo(js), pad=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", frameon=False)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    fig.tight_layout()
    fig.savefig(destino, dpi=300)
    plt.close(fig)


def main():
    for m, pasta in PASTAS.items():
        pm = PathManager("qumodes", pasta)
        dir_runs = pm.get_file_path("x", subdir="runs").parent
        arquivos = sorted(glob.glob(os.path.join(dir_runs, "C*_K*.json")))
        if not arquivos:
            print(f"[M{m}] nenhum JSON em {dir_runs}")
            continue
        for arq in arquivos:
            with open(arq, encoding="utf-8") as fh:
                js = json.load(fh)
            destino = pm.get_file_path(f"espectro_{js['caso']}.png", is_figure=True)
            figura_espectro(js, destino)
            print(f"[M{m}] {destino}")


if __name__ == "__main__":
    main()
