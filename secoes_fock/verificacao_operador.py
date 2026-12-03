"""Conferência: Hamiltoniano montado LITERALMENTE pelas equações do texto
(projetores e operadores de número embutidos por produto tensorial) contra a
energia vetorizada usada na varredura.

Como todos os operadores são diagonais na base de Fock, cada operador é guardado
pela sua diagonal e o produto de operadores vira produto elemento a elemento.
Só para dimensões pequenas (o vetor completo fica na memória).
"""
from __future__ import annotations

from functools import reduce
from typing import Dict, List, Optional

import numpy as np

from .varredura import indices_para_digitos


def _embutir(local: np.ndarray, modo: int, n_modos: int, d: int) -> np.ndarray:
    fatores = [local if m == modo else np.ones(d) for m in range(n_modos)]
    return reduce(np.kron, fatores)


def _todas_energias(energia_fn, n_modos: int, d: int) -> np.ndarray:
    idx = np.arange(d ** n_modos, dtype=np.int64)
    E, _ = energia_fn(indices_para_digitos(idx, n_modos, d))
    return E


# ------------------------------------------------------------------ modelagens 2 e 3
def operador_fock(dist: np.ndarray, demandas: List[int], capacidades: Optional[List[int]],
                  n_veiculos: int, p: Dict[str, float]) -> np.ndarray:
    D = np.asarray(dist, dtype=float)
    C = len(D) - 1
    R, K = C, n_veiculos
    d = R * K

    def nivel(a: int, k: int) -> int:          # a, k a partir de 1
        return (k - 1) * R + (a - 1)

    def Pi(cid: int, a: int, k: int) -> np.ndarray:  # cid a partir de 1
        e = np.zeros(d)
        e[nivel(a, k)] = 1.0
        return _embutir(e, cid - 1, C, d)

    um = np.ones(d ** C)
    Nop = {(a, k): sum(Pi(c, a, k) for c in range(1, C + 1))
           for a in range(1, R + 1) for k in range(1, K + 1)}
    Eop = {(a, k): reduce(np.multiply, [um - Pi(c, a, k) for c in range(1, C + 1)])
           for a in range(1, R + 1) for k in range(1, K + 1)}

    H_cost = np.zeros(d ** C)
    for k in range(1, K + 1):
        H_cost += sum(D[0, c] * Pi(c, 1, k) for c in range(1, C + 1))
        for a in range(1, R):
            for i in range(1, C + 1):
                for j in range(1, C + 1):
                    if i != j:
                        H_cost += D[i, j] * Pi(i, a, k) * Pi(j, a + 1, k)
            H_cost += sum(D[c, 0] * Pi(c, a, k) * Eop[(a + 1, k)] for c in range(1, C + 1))
        H_cost += sum(D[c, 0] * Pi(c, R, k) for c in range(1, C + 1))

    H_col = sum(Nop[s] * (Nop[s] - um) for s in Nop)
    H_gap = sum(Eop[(a, k)] * Nop[(a + 1, k)] for k in range(1, K + 1) for a in range(1, R))
    H_cap = np.zeros(d ** C)
    if capacidades is not None and K > 1:
        for k in range(1, K + 1):
            Qk = sum(demandas[c] * Pi(c, a, k) for c in range(1, C + 1) for a in range(1, R + 1))
            H_cap += np.maximum(0.0, Qk - capacidades[k - 1]) ** 2   # cálculo funcional
    return H_cost + p["lambda_col"] * H_col + p["lambda_gap"] * H_gap + p["lambda_cap"] * H_cap


def conferir_fock(dist, demandas, capacidades, n_veiculos, p, energia_fn) -> Dict:
    C = len(dist) - 1
    d = C * n_veiculos
    H_lit = operador_fock(dist, demandas, capacidades, n_veiculos, p)
    E_vet = _todas_energias(energia_fn, C, d)
    return {"dimensao": int(d ** C), "max_dif_abs": float(np.abs(H_lit - E_vet).max())}
