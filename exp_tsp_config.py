"""
exp_tsp_config.py — decodificação do fundamental do TSP (V = 1) em todos os cutoffs.

Pergunta (Resultados, Seção 4, "TSP no estudo de cutoff", caminho 2): no estudo de
energia (C=5, semente 42) o TSP só foi decodificado em d = 5, 7, 9, e em nenhum deles
a solução mais provável do fundamental é a ótima, enquanto o VRP 10/10 acerta de
d = 5 a 25. Com K = 1 não há viés de perfil. A falha do TSP é de resolução (R = 5
posições numa só quadratura) e some com o cutoff, ou persiste?

O cálculo é o mesmo do bloco energia_configuracao (exp_energia_cutoff.energia_vs_cutoff,
decodificação só nas configurações válidas, topk no JSON). Este módulo só lê o que
foi gravado e faz:

  resumo_tsp(...)   tabela por cutoff: E0 (e a diferença para o estudo de energia
                    anterior), ρ, a solução mais provável é a ótima (critério
                    estrito), P(ótima | válida) contra o acaso, melhor rota entre os
                    disparos (critério fraco da Tabela 5.5) e as 5 soluções mais
                    prováveis com custo e massa. Confere também os λ esperados.
  figura_rho(...)   ρ contra o cutoff: TSP, VRP igual (10/10) e VRP desigual (12/8)
                    no mesmo gráfico (marcador cheio = a mais provável é a ótima).

Tudo passa pelo PathManager (saidas.caminho / saidas.gerenciador). Nada aqui
diagonaliza: rode o bloco "tsp_configuracao" do exp_run.py.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from saidas import caminho, gerenciador

plt.switch_backend("Agg")

# λ do estudo de energia para C=5, V=1 (memória do projeto); só para conferência
LAMBDAS_ESPERADOS_TSP = dict(lambda_col=182.52, lambda_gap=100.01, lambda_vehicle=0.0,
                             lambda_cap=0.0, lambda_disc=5.0, lambda_exc=0.0)


def _ler_json(pasta, C, V):
    p = caminho(f"energia_cutoff_c{C}_v{V}.json", pasta, subdir="runs")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _f(x, fmt):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if np.isnan(x) else format(x, fmt)


def conferir_lambdas(par, esperados=LAMBDAS_ESPERADOS_TSP, tol=0.01):
    """Compara os λ usados com os do estudo de energia (2 casas decimais)."""
    print("\nConferência dos λ (devem repetir o estudo de energia):")
    tudo_ok = True
    for chave, alvo in esperados.items():
        usado = par.get(chave)
        ok = usado is not None and abs(float(usado) - alvo) <= tol
        tudo_ok &= ok
        print(f"  {chave:<12} usado = {_f(usado, '.2f'):>8}   esperado = {alvo:>8.2f}   "
              f"{'ok' if ok else 'DIFERENTE'}")
    print(f"  gap_form = {par.get('gap_form', '—')}   (esperado: soma)")
    return tudo_ok


def resumo_tsp(pasta, pasta_referencia, C=5, V=1):
    """Imprime a tabela do TSP por cutoff e grava tsp_por_cutoff.csv na pasta."""
    js = _ler_json(pasta, C, V)
    if js is None:
        print(f"resumo_tsp: JSON de C={C} V={V} não encontrado em {pasta}")
        return []
    ref = _ler_json(pasta_referencia, C, V)
    e0_ref = {}
    if ref is not None:
        e0_ref = {int(r["cutoff"]): float(r["E0"]) for r in ref["tabela"]
                  if r.get("status") == "OK"}

    par = js["hamiltoniano"]["parametros"]
    conferir_lambdas(par)
    bf = js["forca_bruta"]
    print(f"\nC*={bf['custo']:.4f}   rotas ótimas={bf['rotas']}   "
          f"#ótimas={bf['n_otimas']}   #viáveis={bf['n_viaveis']}")

    print("\n" + "=" * 118)
    print(f"TSP (C={C}, V={V}): FUNDAMENTAL DECODIFICADO EM CADA CUTOFF")
    print("estrito = a solução mais provável é a ótima;  fraco = melhor rota dos disparos é a "
          "ótima E P(ót|vál) >= 2x acaso")
    print("=" * 118)
    print(f"{'d':>4}{'E0':>11}{'ΔE0 ref':>10}{'ρ':>9}{'estrito':>9}{'P(ót|vál)':>11}"
          f"{'acaso':>9}{'razão':>8}{'fraco':>7}{'custo top':>11}{'massa top':>11}")
    linhas = []
    for r in js["tabela"]:
        d = int(r["cutoff"])
        if r.get("status") != "OK":
            print(f"{d:>4}  {r.get('status')}")
            continue
        dref = (r["E0"] - e0_ref[d]) if d in e0_ref else float("nan")
        p_cond = r.get("gs_p_ot_cond", float("nan"))
        acaso = r.get("acaso_p_ot_cond", float("nan"))
        razao = (p_cond / acaso) if acaso and not np.isnan(acaso) else float("nan")
        estrito = r.get("gs_top_otima")
        fraco = (int(bool(r.get("gs_ok_custo")) and razao >= 2.0)
                 if "gs_ok_custo" in r else None)
        print(f"{d:>4}{r['E0']:>11.3f}{_f(dref, '.1e'):>10}{_f(r.get('gs_rho'), '.2f'):>9}"
              f"{('sim' if estrito else 'não') if estrito is not None else '—':>9}"
              f"{_f(p_cond, '.4f'):>11}{_f(acaso, '.4f'):>9}{_f(razao, '.2f'):>8}"
              f"{('sim' if fraco else 'não') if fraco is not None else '—':>7}"
              f"{_f(r.get('gs_top_custo'), '.3f'):>11}{_f(r.get('gs_top_massa'), '.4f'):>11}")
        linha = dict(C=C, V=V, cutoff=d, E0=r["E0"], E0_referencia=e0_ref.get(d),
                     dif_E0_referencia=dref, c_star=r["c_star"], rho=r.get("gs_rho"),
                     estrito_top_otima=estrito, p_otima_cond_valida=p_cond,
                     acaso_p_otima_cond_valida=acaso, razao_sobre_acaso=razao,
                     melhor_disparo_otima=r.get("gs_ok_custo"), fraco=fraco,
                     custo_top=r.get("gs_top_custo"), massa_top=r.get("gs_top_massa"))
        linhas.append(linha)

    # as 5 soluções mais prováveis de cada cutoff
    print("\nAS 5 SOLUÇÕES MAIS PROVÁVEIS (massa somada sobre os arranjos da mesma rota)")
    for d_txt, tk in sorted(js.get("topk", {}).items(), key=lambda kv: int(kv[0])):
        print(f"\n  d={d_txt}  P(válida)={tk['p_valid']:.4f}")
        for i, s in enumerate(tk["solucoes"], 1):
            rel = 100.0 * (s["custo"] / bf["custo"] - 1.0)
            print(f"    {i}. massa={s['massa']:.4f}  custo={s['custo']:.3f} (+{rel:.1f}%)  "
                  f"{'ÓTIMA' if s['otima'] else '     '}  rotas={s['rotas']}")

    destino = caminho("tsp_por_cutoff.csv", pasta)
    if linhas:
        import csv
        with open(destino, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(linhas[0].keys()))
            w.writeheader()
            w.writerows(linhas)
        print(f"\ntabela gravada em {destino}")
    return linhas


def figura_rho(series, pasta_destino, C=5, nome="rho_vs_cutoff_tsp_vrp.png"):
    """series: lista de (rótulo, pasta, V). ρ do fundamental contra o cutoff, em log.
    Marcador cheio: a solução mais provável é a ótima; vazio: não é."""
    fig, ax = plt.subplots(figsize=(8, 5))
    marcadores = ["o", "s", "^", "D"]
    for i, (rotulo, pasta, V) in enumerate(series):
        js = _ler_json(pasta, C, V)
        if js is None:
            print(f"figura_rho: sem dados de {rotulo} ({pasta}); série omitida")
            continue
        ok = [r for r in js["tabela"] if r.get("status") == "OK" and "gs_rho" in r]
        if not ok:
            continue
        ds = np.array([r["cutoff"] for r in ok], dtype=float)
        rho = np.array([r["gs_rho"] for r in ok], dtype=float)
        top = np.array([bool(r["gs_top_otima"]) for r in ok])
        cor, mk = f"C{i}", marcadores[i % len(marcadores)]
        ax.plot(ds, rho, "-", color=cor, lw=1.2, alpha=0.7)
        ax.plot(ds[top], rho[top], mk, color=cor, ms=7, label=f"{rotulo}: mais provável é a ótima")
        ax.plot(ds[~top], rho[~top], mk, mfc="white", mec=cor, ms=7,
                label=f"{rotulo}: mais provável não é a ótima")
    ax.axhline(1.0, ls="--", lw=1.0, color="gray", label="acaso ($\\rho = 1$)")
    ax.set_yscale("log")
    ax.set_xlabel("Cutoff $d$")
    ax.set_ylabel("$\\rho = P(\\mathrm{ótima}) / P_{\\mathrm{uniforme}}(\\mathrm{ótima})$")
    ax.set_title(f"Fundamental decodificado contra o cutoff — {C} cidades")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    destino = gerenciador(pasta_destino).get_file_path(nome, is_figure=True)
    fig.savefig(destino, dpi=300)
    plt.close(fig)
    print(f"figura gravada em {destino}")
