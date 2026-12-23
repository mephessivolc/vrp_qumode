"""
grafico_overhead_perfil.py — figura da diferença de overhead de codificação entre
os perfis de rota (1, 3) e (2, 2), a partir do resultado_f_overhead.txt.

Origem dos dados: bloco "fatorado_overhead" do exp_run.py (exp_fatorado.
overhead_por_perfil; C=4, V=2, semente 42, 72 configurações válidas, avaliador
fatorado de estados-produto), gravado em <raiz>/qumodes/caminho_b/
resultado_f_overhead.txt. O arquivo traz, para gap_form = soma e predecessor e
para d = 8, 12, 16, 24, 32, 48, 64, a linha "diferença" ((1, 3) menos (2, 2)) por
termo: dist-custo, col, gap, vehicle, disc e total.

NÃO roda simulação: só lê o .txt e desenha. Script independente (como
grafico_energia_cutoff.py): não é chamado pelo exp_run.py, passa pelo
PathManager e deve ficar na pasta do exp_run.py, ao lado do path.py.

Saídas em qumodes/caminho_b:
    figures/overhead_perfil_vs_d.png   diferença total e do termo de lacuna contra d,
                                       em log-log, nas duas formas, com o ajuste
                                       ~ d^(-s) da diferença total
    tabela_overhead_perfil.csv         os valores desenhados

Uso:  python grafico_overhead_perfil.py
"""
import csv
import re

import matplotlib.pyplot as plt
import numpy as np

from path import PathManager

plt.switch_backend("Agg")

PASTA = "caminho_b"
ARQUIVO = "resultado_f_overhead.txt"
TERMOS = ("dist-custo", "col", "gap", "vehicle", "disc", "total")
CORES = {"soma": "#2a7de1", "predecessor": "#f07c32"}

_RE_FORMA = re.compile(r"gap_form=(\w+)")
_RE_D = re.compile(r"^\s*(\d+)\s+\(\d+,\s*\d+\)")
_RE_DIF = re.compile(r"^\s*diferença\s+(.*?)\s+\(\(")


def ler_diferencas(caminho):
    """{forma: {d: {termo: valor}}} a partir das linhas 'diferença' do .txt."""
    dados, forma, d_atual = {}, None, None
    with open(caminho, encoding="utf-8") as fh:
        for linha in fh:
            m = _RE_FORMA.search(linha)
            if m:
                forma = m.group(1)
                dados.setdefault(forma, {})
                continue
            m = _RE_D.match(linha)
            if m:
                d_atual = int(m.group(1))
                continue
            m = _RE_DIF.match(linha)
            if m and forma is not None and d_atual is not None:
                valores = [float(v) for v in m.group(1).split()]
                if len(valores) != len(TERMOS):
                    raise ValueError(f"linha 'diferença' inesperada em d={d_atual}: {linha!r}")
                dados[forma][d_atual] = dict(zip(TERMOS, valores))
    if not dados:
        raise ValueError(f"nenhuma tabela 'gap_form=' encontrada em {caminho}")
    return dados


def ajuste_potencia(ds, ys):
    """y ~ A d^(-s) por mínimos quadrados em log-log; devolve (A, s)."""
    inclinacao, intercepto = np.polyfit(np.log(ds), np.log(ys), 1)
    return float(np.exp(intercepto)), float(-inclinacao)


def _virgula(x, casas=2):
    return f"{x:.{casas}f}".replace(".", ",")


def gerar():
    pm = PathManager("qumodes", PASTA)
    origem = pm.get_file_path(ARQUIVO)
    dados = ler_diferencas(origem)

    fig, ax = plt.subplots(figsize=(8, 5))
    linhas_csv = []
    for forma, por_d in dados.items():
        ds = np.array(sorted(por_d), dtype=float)
        total = np.array([por_d[int(d)]["total"] for d in ds])
        gap = np.array([por_d[int(d)]["gap"] for d in ds])
        A, s = ajuste_potencia(ds, total)
        cor = CORES.get(forma, None)
        ax.plot(ds, total, "o-", color=cor, lw=1.8,
                label=f"total, forma {forma}  (ajuste $\\propto d^{{-{_virgula(s)}}}$)")
        ax.plot(ds, gap, "s--", color=cor, lw=1.2, alpha=0.8,
                label=f"só termo de lacuna, forma {forma}")
        print(f"gap_form={forma}: diferença total {_virgula(total[0])} (d={int(ds[0])}) "
              f"-> {_virgula(total[-1])} (d={int(ds[-1])}); ajuste A={_virgula(A)}, s={_virgula(s, 3)}")
        for d in ds:
            linha = {"gap_form": forma, "d": int(d)}
            linha.update(por_d[int(d)])
            linhas_csv.append(linha)

    ax.set_xscale("log")
    ax.set_yscale("log")
    marcas = sorted({d for por_d in dados.values() for d in por_d})
    ax.set_xticks(marcas)
    ax.set_xticklabels([str(d) for d in marcas])
    ax.set_xlabel("corte $d$ (níveis por modo)")
    ax.set_ylabel("diferença de overhead, perfil (1, 3) menos (2, 2)")
    ax.set_title("Overhead de codificação entre perfis de rota — C = 4, K = 2", pad=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    fig.tight_layout()
    destino_fig = pm.get_file_path("overhead_perfil_vs_d.png", is_figure=True)
    fig.savefig(destino_fig, dpi=300)
    plt.close(fig)

    destino_csv = pm.get_file_path("tabela_overhead_perfil.csv")
    with open(destino_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["gap_form", "d", *TERMOS])
        w.writeheader()
        w.writerows(linhas_csv)
    print(f"figura: {destino_fig}\ntabela: {destino_csv}")


if __name__ == "__main__":
    gerar()
