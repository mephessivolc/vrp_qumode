"""
grafico_energia_cutoff.py — gráficos da relação entre o cutoff e a menor energia de H,
a partir do energia_cutoff.csv. NÃO roda simulação: só lê o CSV e desenha.

Origem dos dados
----------------
Estudo de energia contra o cutoff (exp_energia_cutoff.py, bloco "energia_cutoff" do
exp_run.py): diagonalização exata de H, sem VQE, com 5 cidades e cutoffs ímpares de
5 a 29. O CSV fica em <raiz do PathManager>/qumodes/vqe_cutoff/energia_cutoff.csv e
pode acumular várias execuções; as séries são separadas por (V, capacidade):

    TSP                        V = 1
    VRP, capacidade igual      V >= 2 e Q igual para todos os veículos (ex.: 10)
    VRP, capacidade desigual   V >= 2 e Q diferente por veículo (ex.: 12/8)

Se o mesmo (série, cutoff) aparecer mais de uma vez, vale a ÚLTIMA linha.
Só entram linhas com status OK (as puladas por memória ficam fora).

Figuras (PNG, 300 dpi, em vqe_cutoff/figures/)
----------------------------------------------
    energia_vs_cutoff.png       E0(d) de cada série, com a reta do C* de cada uma
    sobra_relativa_cutoff.png   (E0 - C*)/C* contra d, em log-log: a aproximação ao
                                ótimo, comparável entre séries com C* diferentes
    incremento_cutoff.png       queda de energia entre cutoffs consecutivos,
                                (E0(d_ant) - E0(d))/(d - d_ant): se a energia estiver
                                convergindo, esses incrementos tendem a zero
Tabela
------
    tabela_energia_cutoff.csv   os valores desenhados, uma linha por (série, cutoff)

Execução
--------
Script independente: NÃO é chamado pelo exp_run.py. Rodar a partir da raiz do
projeto (onde está path.py):  python grafico_energia_cutoff.py
Leitura e gravação passam pelo PathManager("qumodes", "vqe_cutoff"), então o CSV é
procurado e as figuras são gravadas na mesma raiz usada pelas simulações
(OUTPUT_DIR, ou /home-ext/clovis/results, ou results/).

Cuidado de leitura: E0 decrescente com o cutoff NÃO significa E0 -> C*. Nos dados
atuais E0 ainda está 5 a 6 vezes acima de C* no maior cutoff, e a queda é em degraus.
O que a figura sustenta é a monotonia e a redução da sobra, não a convergência ao ótimo.
"""
import csv
import math
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from path import PathManager

CORES = {"TSP": "tab:blue", "VRP_igual": "tab:red", "VRP_desigual": "tab:orange"}
MARCADORES = {"TSP": "o", "VRP_igual": "s", "VRP_desigual": "^"}


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _serie(V, q_texto):
    """Chave e rótulo da série a partir do número de veículos e do texto de Q
    ('1.0', '10', '10.0' = igual; '12/8' = desigual)."""
    V = int(V)
    if V == 1:
        return "TSP", "TSP (V=1)"
    q = str(q_texto).strip()
    if "/" in q:
        valores = [_f(x) for x in q.split("/")]
        if len({round(v, 9) for v in valores}) > 1:
            return "VRP_desigual", f"VRP (V={V}), capacidade desigual Q={q}"
        q = q.split("/")[0]
    return "VRP_igual", f"VRP (V={V}), capacidade igual Q={_f(q):g}"


def carregar(arquivo):
    """{chave: dict(rotulo, c_star, pontos={cutoff: E0})}, só linhas OK; a última
    ocorrência de (série, cutoff) prevalece."""
    series = OrderedDict()
    with open(arquivo, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("status") != "OK" or r.get("E0") in (None, ""):
                continue
            chave, rotulo = _serie(r["V"], r["Q"])
            s = series.setdefault(chave, dict(rotulo=rotulo, pontos={}))
            s["rotulo"] = rotulo
            s["c_star"] = _f(r["c_star"])
            s["C"] = int(r["C"])
            s["pontos"][int(r["cutoff"])] = _f(r["E0"])
    for s in series.values():
        ds = sorted(s["pontos"])
        s["d"] = np.array(ds, dtype=float)
        s["E0"] = np.array([s["pontos"][d] for d in ds])
    return series


def _salvar(fig, gm, nome):
    fig.tight_layout()
    fig.savefig(gm.get_file_path(nome, is_figure=True), dpi=300)
    plt.close(fig)


def figura_energia(series, gm, C):
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, s in series.items():
        cor = CORES.get(k, "tab:gray")
        ax.plot(s["d"], s["E0"], marker=MARCADORES.get(k, "o"), color=cor, lw=1.6,
                label=f"{s['rotulo']}: $E_0(d)$")
        ax.axhline(s["c_star"], ls="--", lw=1.0, color=cor, alpha=0.8,
                   label=f"{s['rotulo']}: $C^*$ = {s['c_star']:.2f}")
    ax.set_xlabel("Cutoff $d$")
    ax.set_ylabel("Menor energia de $H$")
    ax.set_title(f"Menor energia de $H$ contra o cutoff — {C} cidades")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="center right")
    _salvar(fig, gm, "energia_vs_cutoff.png")


def figura_sobra(series, gm, C):
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, s in series.items():
        rel = (s["E0"] - s["c_star"]) / s["c_star"]
        ok = rel > 0
        ax.loglog(s["d"][ok], rel[ok], marker=MARCADORES.get(k, "o"),
                  color=CORES.get(k, "tab:gray"), lw=1.6, label=s["rotulo"])
    ax.set_xlabel("Cutoff $d$")
    ax.set_ylabel("Sobra relativa $(E_0 - C^*)/C^*$")
    ax.set_title(f"Aproximação da menor energia ao custo ótimo — {C} cidades")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    _salvar(fig, gm, "sobra_relativa_cutoff.png")


def figura_incremento(series, gm, C):
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, s in series.items():
        if s["d"].size < 2:
            continue
        dd = np.diff(s["d"])
        queda = -np.diff(s["E0"]) / dd          # positiva quando E0 cai
        meio = s["d"][1:]
        ax.plot(meio, queda, marker=MARCADORES.get(k, "o"),
                color=CORES.get(k, "tab:gray"), lw=1.4, label=s["rotulo"])
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Cutoff $d$")
    ax.set_ylabel("Queda de energia por unidade de cutoff\n"
                  "$[E_0(d_{ant}) - E_0(d)]\\,/\\,(d - d_{ant})$")
    ax.set_title(f"Incremento da menor energia entre cutoffs consecutivos — {C} cidades")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    _salvar(fig, gm, "incremento_cutoff.png")


def tabela(series, gm):
    destino = gm.get_file_path("tabela_energia_cutoff.csv")
    with open(destino, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["serie", "cutoff", "E0", "c_star", "E0_menos_cstar",
                    "sobra_relativa", "E0_sobre_cstar", "queda_desde_cutoff_anterior"])
        for s in series.values():
            for i, (d, e) in enumerate(zip(s["d"], s["E0"])):
                queda = "" if i == 0 else f"{s['E0'][i - 1] - e:.6f}"
                w.writerow([s["rotulo"], int(d), f"{e:.6f}", f"{s['c_star']:.6f}",
                            f"{e - s['c_star']:.6f}",
                            f"{(e - s['c_star']) / s['c_star']:.6f}",
                            f"{e / s['c_star']:.6f}", queda])
    return destino


def gerar(pasta="vqe_cutoff", arquivo_csv="energia_cutoff.csv", incluir_desigual=True):
    """Lê <pasta>/<arquivo_csv> pelo PathManager e grava as três figuras e a tabela."""
    gm = PathManager(variable_type="qumodes", sub_folder=pasta)
    origem = gm.get_file_path(arquivo_csv)
    if not origem.exists():
        print(f"Arquivo não encontrado: {origem}")
        return
    series = carregar(origem)
    if not incluir_desigual:
        series.pop("VRP_desigual", None)
    if not series:
        print(f"Nenhuma linha OK em {origem}.")
        return
    C = next(iter(series.values()))["C"]
    figura_energia(series, gm, C)
    figura_sobra(series, gm, C)
    figura_incremento(series, gm, C)
    destino = tabela(series, gm)

    print("=" * 96)
    print(f"GRÁFICOS DE ENERGIA CONTRA O CUTOFF — dados de {origem}")
    print("=" * 96)
    for s in series.values():
        rel = (s["E0"] - s["c_star"]) / s["c_star"]
        passos = np.diff(s["E0"])
        print(f"  {s['rotulo']:<42} cutoffs {int(s['d'][0])}-{int(s['d'][-1])} "
              f"({s['d'].size} pontos)  C*={s['c_star']:.3f}")
        print(f"      E0: {s['E0'][0]:.3f} -> {s['E0'][-1]:.3f}   E0/C*: "
              f"{s['E0'][0] / s['c_star']:.2f} -> {s['E0'][-1] / s['c_star']:.2f}   "
              f"sobra relativa: {rel[0]:.2f} -> {rel[-1]:.2f}   "
              f"monótona: {'sim' if np.all(passos <= 1e-9) else 'não'}")
    print(f"\n  figuras em {gm.get_file_path('', is_figure=True)}")
    print("    energia_vs_cutoff.png, sobra_relativa_cutoff.png, incremento_cutoff.png")
    print(f"  tabela em {destino}")


if __name__ == "__main__":
    gerar()
