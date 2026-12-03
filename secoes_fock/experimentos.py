"""Fase 1 — as três modelagens refeitas, chamadas a partir do exp_run.py.

    rodar_modelo1()  QUBO one-hot em qumodes, poço duplo em x̂ (ħ = 1), C² modos
    rodar_modelo2()  TSP por níveis de Fock, C modos, corte C
    rodar_modelo3()  VRP por níveis de Fock (corte aumentado), C modos, corte C·K

Instâncias: C = 3 a 8 cidades (sem o depósito), semente fixa; para o mesmo C as três
modelagens usam o mesmo grafo. Casos acima do limite de dimensão são registrados
na tabela como "pulado".

Saídas (PathManager do path.py), em uma pasta por modelagem:
    runs/<caso>.json, figures/*.png, tabela_modeloX.csv, instancias.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import figuras
from . import hamiltoniano_fock as hf
from . import modelo1_poco_duplo as m1
from .forca_bruta import forca_bruta_cvrp, forca_bruta_tsp, custo_rota
from .instancias import gerar_instancia, carregar_instancia
from .varredura import varrer
from .verificacao_operador import conferir_fock

TOL = 1e-7
CIDADES = list(range(3, 9))

CONFIG_M1 = {
    "pasta": "fase1_modelo1_poco_duplo",
    "seed": 42,
    # (C, corte d). C = 3: 9 modos; C = 4: 16 modos (d = 3 já dá 4,3e7 estados — horas).
    "casos": [(3, 3), (3, 4), (3, 5), (3, 6), (4, 3)] + [(c, 3) for c in range(5, 9)],
    "dim_max": 5e7,
    "parametros": {},          # sobrescreve alpha, beta, gamma, massa
    "n_top": 10,
}

CONFIG_M2 = {
    "pasta": "fase1_modelo2_tsp_fock",
    "seed": 42,
    "cidades": CIDADES,
    "dim_max": 5e9,
    "n_baixos": 500,
    "verificar_operador_dim_max": 5_000,
    "instancias_json": {},     # opcional: {C: "caminho.json"}
}

CONFIG_M3 = {
    "pasta": "fase1_modelo3_vrp_fock",
    "seed": 42,
    "cidades": CIDADES,
    "n_veiculos": 2,
    "dim_max": 5e9,            # C = 8 com K = 2: 16^8 ≈ 4,3e9 estados (algumas horas)
    "n_baixos": 500,
    "verificar_operador_dim_max": 5_000,
    "instancias_json": {},
}


# --------------------------------------------------------------------- saída
class _Saida:
    def __init__(self, pasta: str):
        from path import PathManager  # path.py do projeto
        self.pm = PathManager(variable_type="qumodes", sub_folder=pasta)

    def arquivo(self, nome: str, figura: bool = False, subdir: str = None) -> Path:
        p = Path(self.pm.get_file_path(nome, is_figure=figura, subdir=subdir))
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def _json(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(type(obj))


def _gravar_json(caminho: Path, dados: Dict):
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2, default=_json)


def _gravar_csv(caminho: Path, linhas: List[Dict]):
    if not linhas:
        return
    campos = []
    for l in linhas:
        for k in l:
            if k not in campos:
                campos.append(k)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)


def _linha_instancia(caso: str, inst) -> Dict:
    return {"caso": caso, "C": inst.n_cidades, "K": inst.n_veiculos, "seed": inst.seed,
            "origem": inst.origem, "coords": json.dumps(inst.coords),
            "demandas": json.dumps(inst.demandas), "capacidades": json.dumps(inst.capacidades),
            "c_max": round(inst.c_max, 6)}


# ------------------------------------------------------------------ modelagem 1
def rodar_modelo1(cfg: Dict = None) -> List[Dict]:
    cfg = {**CONFIG_M1, **(cfg or {})}
    out = _Saida(cfg["pasta"])
    tabela, banco = [], []
    curvas: Dict[int, List] = {}

    for C, d in cfg["casos"]:
        caso = f"C{C}_d{d}"
        M = C * C
        dim = d ** M
        inst = gerar_instancia(C + 1, 1, cfg["seed"])
        D = inst.dist
        if dim > cfg["dim_max"]:
            print(f"[M1] {caso}: {M} modos, dimensão {dim:.2e} > limite — pulado")
            tabela.append({"C": C, "d": d, "modos": M, "dimensao": dim,
                           "status": f"pulado: dimensão {dim:.2e} > {cfg['dim_max']:.0e}"})
            continue
        print(f"[M1] {caso}: {M} modos, dimensão {dim:,}")

        bf = forca_bruta_tsp(D)
        Cst = bf["C_otimo"]
        otimas = [s[1] for s in bf["solucoes_otimas"]]
        p = {**m1.parametros_padrao(D), **cfg["parametros"]}

        classico = m1.potencial_classico(D, p) if C <= 4 else None

        H = m1.Hamiltoniano(D, d, p)
        r = m1.fundamental(H)
        psi = r["psi"]
        comp = H.componentes(psi)
        Xexp = H.esperanca_x(psi)

        P = m1.distribuicao_binaria(H, psi)
        ordem = np.argsort(P)[::-1]
        valida = np.zeros(P.size, dtype=bool)
        otima = np.zeros(P.size, dtype=bool)
        top = []
        for b in range(P.size):
            rota_b = m1.matriz_para_rota(m1.bits_para_matriz(b, C))
            if rota_b is not None:
                valida[b] = True
                otima[b] = any(rota_b == o for o in otimas)
        for b in ordem[:cfg["n_top"]]:
            Xb = m1.bits_para_matriz(int(b), C)
            rota_b = m1.matriz_para_rota(Xb)
            top.append({"bits": int(b), "P": float(P[b]), "matriz": Xb.tolist(), "rota": rota_b,
                        "custo": None if rota_b is None else custo_rota(D, rota_b),
                        "classe": "ótima" if otima[b] else ("válida" if valida[b] else "inválida")})

        mais_provavel = top[0]
        res = {
            "E0": r["energias"][0], "energias": r["energias"], "tempo_s": r["tempo_s"],
            "componentes_E0": comp, "esperanca_x": Xexp.tolist(),
            "soma_P": float(P.sum()), "P_valida": float(P[valida].sum()),
            "P_otima": float(P[otima].sum()),
            "P_otima_acaso": float(otima.sum()) / P.size,
            "mais_provavel": mais_provavel, "top": top,
        }
        _gravar_json(out.arquivo(f"{caso}.json", subdir="runs"), {
            "modelagem": 1, "caso": caso, "C": C, "d": d, "modos": M, "dimensao": dim,
            "hbar": m1.HBAR, "pad_truncagem": m1.PAD, "instancia": inst.para_dict(),
            "parametros": p, "forca_bruta": bf, "conferencia_classica": classico,
            "resultado": res})

        figuras.prob_configuracoes(
            [{"rotulo": ("V0→" + "→".join(f"V{c}" for c in t["rota"]) + "→V0") if t["rota"]
              else f"inválida #{t['bits']}", "P": t["P"], "classe": t["classe"]} for t in top],
            f"Modelagem 1 — configurações mais prováveis, C = {C}, d = {d}",
            out.arquivo(f"prob_{caso}.png", figura=True))
        if mais_provavel["rota"]:
            figuras.rota(inst.coords, {1: mais_provavel["rota"]},
                         f"Modelagem 1 — configuração mais provável, C = {C}, d = {d}",
                         out.arquivo(f"rota_{caso}.png", figura=True))
        curvas.setdefault(C, []).append((d, res["E0"], Cst))

        tabela.append({
            "C": C, "d": d, "modos": M, "dimensao": dim, "status": "ok",
            "C_otimo": round(Cst, 6), "E0": round(res["E0"], 6),
            "E1_menos_E0": round(r["energias"][1] - r["energias"][0], 6) if len(r["energias"]) > 1 else None,
            "mais_provavel_otima": mais_provavel["classe"] == "ótima",
            "P_mais_provavel": round(mais_provavel["P"], 6),
            "P_valida": round(res["P_valida"], 6), "P_otima": round(res["P_otima"], 6),
            "P_otima_acaso": round(res["P_otima_acaso"], 6),
            "classico_min_igual_C_otimo": None if classico is None else abs(classico["minimo"] - Cst) < TOL,
            "tempo_s": round(r["tempo_s"], 3)})
        banco.append(_linha_instancia(caso, inst))
        print(f"      C* = {Cst:.4f}  E0 = {res['E0']:.4f}  mais provável = {mais_provavel['classe']}"
              f"  P(ótima) = {res['P_otima']:.4f}  tempo = {r['tempo_s']:.1f} s")

    for C, pts in curvas.items():
        if len(pts) > 1:
            pts.sort()
            figuras.energia_vs_corte([x[0] for x in pts], [x[1] for x in pts], pts[0][2],
                                     f"Modelagem 1 — menor energia contra o corte, C = {C}",
                                     out.arquivo(f"energia_vs_corte_C{C}.png", figura=True))
    _gravar_csv(out.arquivo("tabela_modelo1.csv"), tabela)
    _gravar_csv(out.arquivo("instancias.csv"), banco)
    return tabela


# ------------------------------------------------------------ modelagens 2 e 3
def _rodar_fock(cfg: Dict, K: int, nome_tabela: str, rotulo: str) -> List[Dict]:
    out = _Saida(cfg["pasta"])
    tabela, banco = [], []

    for C in cfg["cidades"]:
        N = C + 1
        d = C * K
        dim = d ** C
        caso = f"C{C}_K{K}"
        if dim > cfg["dim_max"]:
            print(f"[{rotulo}] {caso}: dimensão {dim:.2e} > limite — pulado")
            tabela.append({"C": C, "K": K, "corte": d, "modos": C, "dimensao": dim,
                           "status": f"pulado: dimensão {dim:.2e} > {cfg['dim_max']:.0e}"})
            continue
        print(f"[{rotulo}] {caso}: {C} modos, corte {d}, dimensão {dim:,}")
        arq = cfg["instancias_json"].get(C)
        inst = carregar_instancia(Path(arq)) if arq else gerar_instancia(N, K, cfg["seed"])
        D = inst.dist
        bf = forca_bruta_tsp(D) if K == 1 else forca_bruta_cvrp(D, inst.demandas, inst.capacidades, K)
        Cst = bf["C_otimo"]
        p = hf.parametros_padrao(D, K)
        fn = hf.energia_fn(D, inst.demandas, inst.capacidades, K, p)

        res = varrer(C, d, fn, n_baixos=cfg["n_baixos"], tol=TOL)

        fund = [hf.decodificar(i, C, K) for i in res["fundamentais_idx"]]
        custos_fund = [sum(custo_rota(D, r) for r in f["rotas"].values()) for f in fund]
        checagens = {
            "E0_igual_C_otimo": abs(res["E0"] - Cst) < TOL,
            "fundamentais_todos_viaveis": res["fundamentais_todos_viaveis"],
            "min_viavel_igual_C_otimo": abs(res["min_viavel"] - Cst) < TOL,
            "n_viaveis_igual_forca_bruta": res["n_viaveis"] == bf["n_viaveis_rotuladas"],
            "rotas_fundamentais_otimas": all(abs(c - Cst) < TOL for c in custos_fund),
        }
        op = None
        if dim <= cfg["verificar_operador_dim_max"]:
            op = conferir_fock(D, inst.demandas, inst.capacidades, K, p, fn)

        _gravar_json(out.arquivo(f"{caso}.json", subdir="runs"), {
            "modelagem": 2 if K == 1 else 3, "caso": caso, "C": C, "K": K, "R": C, "corte": d,
            "modos": C, "instancia": inst.para_dict(), "parametros": p, "forca_bruta": bf,
            "varredura": res, "fundamentais": fund, "custos_fundamentais": custos_fund,
            "checagens": checagens, "separacao_inviavel": res["min_inviavel"] - Cst,
            "conferencia_operador": op})

        titulo = "TSP" if K == 1 else f"VRP K = {K}"
        figuras.espectro_baixo(res["baixos_E"], res["baixos_viavel"], Cst, res["min_inviavel"],
                               f"{rotulo} — {titulo}, C = {C}, corte {d}",
                               out.arquivo(f"espectro_{caso}.png", figura=True))
        if fund:
            figuras.rota(inst.coords, fund[0]["rotas"],
                         f"{rotulo} — estado fundamental, {titulo}, C = {C}",
                         out.arquivo(f"rota_{caso}.png", figura=True))

        tabela.append({
            "C": C, "K": K, "corte": d, "modos": C, "dimensao": dim, "status": "ok",
            "capacidades": None if inst.capacidades is None else "/".join(map(str, inst.capacidades)),
            "C_otimo": round(Cst, 6), "E0": round(res["E0"], 6),
            "menor_E_inviavel": round(res["min_inviavel"], 6),
            "n_viaveis": res["n_viaveis"], "n_viaveis_forca_bruta": bf["n_viaveis_rotuladas"],
            "n_fundamentais": len(res["fundamentais_idx"]),
            "degenerescencia_truncada": res["degenerescencia_truncada"],
            "fundamental_otimo": all(checagens.values()),
            "dif_operador": None if op is None else op["max_dif_abs"],
            "tempo_s": round(res["tempo_s"], 3)})
        banco.append(_linha_instancia(caso, inst))
        print(f"      C* = {Cst:.4f}  E0 = {res['E0']:.4f}  ótimo = {tabela[-1]['fundamental_otimo']}"
              f"  tempo = {res['tempo_s']:.1f} s")

    _gravar_csv(out.arquivo(nome_tabela), tabela)
    _gravar_csv(out.arquivo("instancias.csv"), banco)
    return tabela


def rodar_modelo2(cfg: Dict = None) -> List[Dict]:
    cfg = {**CONFIG_M2, **(cfg or {})}
    tab = _rodar_fock(cfg, 1, "tabela_modelo2.csv", "M2")
    figuras.dimensoes(CIDADES, _Saida(cfg["pasta"]).arquivo("dimensoes.png", figura=True))
    return tab


def rodar_modelo3(cfg: Dict = None) -> List[Dict]:
    cfg = {**CONFIG_M3, **(cfg or {})}
    return _rodar_fock(cfg, cfg["n_veiculos"], "tabela_modelo3.csv", "M3")
