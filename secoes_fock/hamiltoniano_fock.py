"""Seção 3.2 — TSP e VRP por níveis de Fock.

Um qumode por cidade (V_1..V_C; o depósito V_0 não tem modo), corte d = R·K com
R = C espaços de rota. O nível ℓ codifica o par (posição a, veículo k):

    ℓ = (k − 1)·R + (a − 1),    a = ℓ mod R + 1,    k = ⌊ℓ / R⌋ + 1

O TSP é o caso K = 1. Notação da tese: K veículos (índice k), λ_col (antes λ_occ).

    H = H_cost + λ_col H_col + λ_gap H_gap + λ_cap H_cap        (diagonal na base de Fock)

Observação: neste módulo o slot ℓ coincide com o nível de Fock, então a contagem
de ocupação N̂_{a,k} é simplesmente o histograma dos níveis.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def parametros_padrao(dist: np.ndarray, n_veiculos: int) -> Dict[str, float]:
    """U = (C + K)·c_max (cota do custo de qualquer solução viável). Violações
    mínimas: H_col ≥ 2, H_gap ≥ 1, H_cap ≥ 1 (demandas inteiras)."""
    C = len(dist) - 1
    U = (C + n_veiculos) * float(dist.max())
    return {"U": U, "lambda_col": U + 1.0, "lambda_gap": U + 1.0,
            "lambda_cap": (U + 1.0) if n_veiculos > 1 else 0.0}


def energia_fn(dist: np.ndarray, demandas: List[int], capacidades: Optional[List[int]],
               n_veiculos: int, p: Dict[str, float]):
    D = np.asarray(dist, dtype=float)
    C = len(D) - 1
    R, K = C, n_veiculos
    d = R * K
    d0 = D[0, 1:]            # saída do depósito para a cidade k
    dret = D[1:, 0]          # retorno da cidade k ao depósito
    Dc = D[1:, 1:]           # entre cidades
    q = np.asarray(demandas[1:], dtype=np.int64)
    Q = None if capacidades is None else np.asarray(capacidades, dtype=np.int64)
    niveis = np.arange(d)

    def fn(dig: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b = dig.shape[0]
        a = dig % R                       # posição (0-based)
        v = dig // R                      # veículo (0-based)

        # N̂_{a,k}: histograma dos níveis
        cont = (dig[:, :, None] == niveis[None, None, :]).sum(axis=1)   # [b, d]

        H_col = (cont * (cont - 1)).sum(axis=1)
        cv = cont.reshape(b, K, R)
        H_gap = ((cv[:, :, :-1] == 0) * cv[:, :, 1:]).sum(axis=(1, 2))

        # custo: saída do depósito (posição 1 de cada veículo)
        custo = (a == 0).astype(float) @ d0
        # deslocamentos i -> j: mesmo veículo e a_j = a_i + 1
        mesmo_v = v[:, :, None] == v[:, None, :]
        seguinte = a[:, None, :] == (a[:, :, None] + 1)
        custo = custo + ((mesmo_v & seguinte) * Dc[None, :, :]).sum(axis=(1, 2))
        # retorno: posição seguinte vazia, ou última posição (a = R)
        prox = np.take_along_axis(cont, np.minimum(dig + 1, d - 1), axis=1)
        volta = (a == R - 1) | (prox == 0)
        custo = custo + volta.astype(float) @ dret

        if Q is not None and K > 1:
            carga = np.stack([((v == kk) * q[None, :]).sum(axis=1) for kk in range(K)], axis=1)
            H_cap = (np.maximum(0, carga - Q[None, :]) ** 2).sum(axis=1)
        else:
            H_cap = np.zeros(b, dtype=np.int64)

        E = custo + p["lambda_col"] * H_col + p["lambda_gap"] * H_gap + p["lambda_cap"] * H_cap
        viol = (H_col + H_gap + H_cap).astype(np.int64)
        return E, viol

    return fn


def decodificar(idx: int, n_cidades: int, n_veiculos: int) -> Dict:
    R, K = n_cidades, n_veiculos
    niv = np.unravel_index(idx, (R * K,) * n_cidades)
    pares = [(int(l) % R + 1, int(l) // R + 1) for l in niv]   # (a, k) por cidade
    rotas = {k: [] for k in range(1, K + 1)}
    for cidade, (a, k) in enumerate(pares, start=1):
        rotas[k].append((a, cidade))
    rotas = {k: [c for _, c in sorted(lst)] for k, lst in rotas.items()}
    return {"niveis": [int(l) for l in niv], "posicao_veiculo": pares, "rotas": rotas}
