"""Referência clássica exata: força bruta para TSP (ciclo) e CVRP."""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Tuple

import numpy as np

TOL = 1e-9


def custo_rota(dist: np.ndarray, rota: List[int]) -> float:
    """Custo de 0 -> rota -> 0 (rota sem o depósito)."""
    if not rota:
        return 0.0
    c = dist[0, rota[0]] + dist[rota[-1], 0]
    for u, v in zip(rota[:-1], rota[1:]):
        c += dist[u, v]
    return float(c)


def _melhor_ordem(dist: np.ndarray, cidades: Tuple[int, ...]) -> Tuple[float, List[List[int]]]:
    """Melhor ordem de visita de um conjunto de cidades a partir do depósito."""
    melhor, ordens = math.inf, []
    for perm in itertools.permutations(cidades):
        c = custo_rota(dist, list(perm))
        if c < melhor - TOL:
            melhor, ordens = c, [list(perm)]
        elif abs(c - melhor) <= TOL:
            ordens.append(list(perm))
    return melhor, ordens


def forca_bruta_tsp(dist: np.ndarray) -> Dict:
    """TSP com depósito 0 fixo. Retorna C*, rotas ótimas (nos dois sentidos) e
    o número de rotas viáveis ((N-1)!)."""
    N = len(dist)
    custo, ordens = _melhor_ordem(dist, tuple(range(1, N)))
    return {"C_otimo": custo,
            "solucoes_otimas": [{1: o} for o in ordens],
            "n_viaveis_rotuladas": math.factorial(N - 1)}


def forca_bruta_cvrp(dist: np.ndarray, demandas: List[int], capacidades: List[int],
                     n_veiculos: int) -> Dict:
    """CVRP com veículos rotulados (veículo vazio permitido).

    Enumera as atribuições cidade -> veículo (K^C); para cada uma, a melhor ordem
    por veículo. Também conta as soluções viáveis ROTULADAS (atribuição + ordem),
    que é exatamente o número de configurações viáveis da codificação da Seção 3.2.
    """
    N = len(dist)
    cidades = list(range(1, N))
    melhor, otimas = math.inf, []
    n_viaveis = 0
    cache: Dict[Tuple[int, ...], Tuple[float, List[List[int]]]] = {}
    for atrib in itertools.product(range(1, n_veiculos + 1), repeat=len(cidades)):
        grupos = {k: tuple(c for c, a in zip(cidades, atrib) if a == k)
                  for k in range(1, n_veiculos + 1)}
        if any(sum(demandas[c] for c in grupos[k]) > capacidades[k - 1]
               for k in grupos):
            continue
        n_viaveis += math.prod(math.factorial(len(g)) for g in grupos.values())
        total, por_veic = 0.0, {}
        for k, g in grupos.items():
            if g not in cache:
                cache[g] = _melhor_ordem(dist, g) if g else (0.0, [[]])
            total += cache[g][0]
            por_veic[k] = cache[g][1]
        if total < melhor - TOL:
            melhor, otimas = total, []
        if abs(total - melhor) <= TOL:
            for combo in itertools.product(*[por_veic[k] for k in sorted(por_veic)]):
                otimas.append({k: list(r) for k, r in zip(sorted(por_veic), combo)})
    if math.isinf(melhor):
        raise ValueError("Instância sem solução viável com as capacidades dadas.")
    return {"C_otimo": melhor, "solucoes_otimas": otimas,
            "n_viaveis_rotuladas": n_viaveis}
