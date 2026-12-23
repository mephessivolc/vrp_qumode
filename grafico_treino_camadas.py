"""
grafico_treino_camadas.py — evolução do treino do VQE (teste de camadas) a partir
dos pontos de controle gravados no JSON da execução.

Origem: vqe_camadas/runs/c5_v2_l<L>_m2.json (C=5, K=2, d=7, semente 42), chave
"checkpoints" (um ponto a cada 30 iterações: it, energia, p_valid, p_otima,
pacerto_16, pacerto_1024, ...). E0 e a probabilidade ótima ao acaso vêm da chave
"resultados" do mesmo JSON.

Figura com dois painéis que compartilham o eixo das iterações:
  em cima  energia <H> do VQE nos pontos de controle, com E0 (fundamental exato)
  embaixo  P(ver a rota ótima em 1.024 medições), com o acaso 1 − (1 − p_u)^1024
           (p_u = probabilidade da ótima sob a distribuição uniforme) e o pico marcado

NÃO roda simulação: só lê o JSON e desenha. Script independente (como
grafico_energia_cutoff.py): não é chamado pelo exp_run.py, passa pelo PathManager
e deve ficar na pasta do exp_run.py, ao lado do path.py.

Saída: vqe_camadas/figures/c5_v2_l<L>_treino.png

Uso:  python grafico_treino_camadas.py          (L = 5)
      python grafico_treino_camadas.py 6        (outra execução do teste, ex.: L = 6)
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from path import PathManager

plt.switch_backend("Agg")

PASTA = "vqe_camadas"
SHOTS = 1024


def _virgula(x, casas=2):
    return f"{x:.{casas}f}".replace(".", ",")


def gerar(L=5):
    pm = PathManager("qumodes", PASTA)
    exp = f"c5_v2_l{L}_m2"
    origem = pm.get_file_path(f"{exp}.json", subdir="runs")
    try:
        with open(origem, encoding="utf-8") as fh:
            js = json.load(fh)
    except FileNotFoundError:
        raise SystemExit(f"Arquivo não encontrado: {origem}")

    cps = js["checkpoints"]
    it = np.array([c["it"] for c in cps], dtype=float)
    energia = np.array([c["energia"] for c in cps], dtype=float)
    p1024 = np.array([c["pacerto_1024"] for c in cps], dtype=float)

    res, cfg = js["resultados"], js["config"]
    e0 = float(res["E0"])
    p_u = float(res["p_otima_uniforme"])
    acaso = 1.0 - (1.0 - p_u) ** SHOTS
    C, K, d = cfg["C"], cfg["V"], cfg["cutoff"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1]})

    # --- energia ---------------------------------------------------------------
    ax1.plot(it, energia, "o-", color="#2a7de1", lw=1.8, ms=4, label="VQE (pontos de controle)")
    ax1.axhline(e0, ls="--", lw=1.2, color="#d62728",
                label=f"fundamental exato: $E_0$ = {_virgula(e0)}")
    ax1.set_ylabel(r"energia $\langle \hat H \rangle$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, frameon=False, loc="upper right")
    ax1.set_title(f"Treino do VQE — $C$ = {C}, $K$ = {K}, $d$ = {d}, $L$ = {L}", pad=10)

    # --- probabilidade de ver a ótima em 1.024 medições -------------------------
    ax2.plot(it, p1024, "o-", color="#f07c32", lw=1.8, ms=4,
             label="P(ver a rota ótima em 1.024 medições)")
    ax2.axhline(acaso, ls=":", lw=1.4, color="#555555",
                label=f"acaso (uniforme): {_virgula(acaso)}")
    k = int(np.argmax(p1024))
    ax2.annotate(f"pico {_virgula(p1024[k])} (it. {int(it[k])})", xy=(it[k], p1024[k]),
                 xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("iteração")
    ax2.set_ylabel("probabilidade")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, frameon=False, loc="lower right")

    for ax in (ax1, ax2):
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
    fig.tight_layout()
    destino = pm.get_file_path(f"{exp}_treino.png", is_figure=True)
    fig.savefig(destino, dpi=300)
    plt.close(fig)

    print(f"L={L}: energia {_virgula(energia[0])} -> {_virgula(energia[-1])} (E0 = {_virgula(e0)}); "
          f"P1024 pico {_virgula(p1024[k])} na it. {int(it[k])}, final {_virgula(p1024[-1])}; "
          f"acaso {_virgula(acaso)}")
    print(f"figura: {destino}")


if __name__ == "__main__":
    gerar(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
