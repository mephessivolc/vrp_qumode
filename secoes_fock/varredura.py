"""Varredura de TODAS as configurações da base de Fock, em blocos.

Como o Hamiltoniano é diagonal, H|l> = E(l)|l>: o espectro completo é o vetor de
energias das configurações. Nada é guardado inteiro: mantêm-se contagens, mínimos
e as `n_baixos` menores energias (com o rótulo viável/inviável).

Ordem dos modos: o modo 0 é o dígito mais significativo (mesma ordem dos eixos de
`all_fock_probs()` do Strawberry Fields).
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Tuple

import numpy as np

# energia_fn(digitos) -> (E, violacao), ambos de tamanho b.
# violacao: soma das penalidades SEM os lambdas (inteira); 0 <=> configuração viável.
EnergiaFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def indices_para_digitos(idx: np.ndarray, n_modos: int, d: int) -> np.ndarray:
    dig = np.empty((idx.size, n_modos), dtype=np.int64)
    tmp = idx.copy()
    for m in range(n_modos - 1, -1, -1):
        dig[:, m] = tmp % d
        tmp //= d
    return dig


def varrer(n_modos: int, d: int, energia_fn: EnergiaFn, tam_bloco: int = 2 ** 18,
           n_baixos: int = 500, tol: float = 1e-7) -> Dict:
    total = d ** n_modos
    t0 = time.perf_counter()

    n_viaveis = 0
    min_viavel, min_inviavel = np.inf, np.inf
    baixos_E = np.empty(0)
    baixos_idx = np.empty(0, dtype=np.int64)
    baixos_ok = np.empty(0, dtype=bool)

    for ini in range(0, total, tam_bloco):
        idx = np.arange(ini, min(ini + tam_bloco, total), dtype=np.int64)
        dig = indices_para_digitos(idx, n_modos, d)
        E, viol = energia_fn(dig)
        ok = viol == 0

        n_viaveis += int(ok.sum())
        if ok.any():
            min_viavel = min(min_viavel, float(E[ok].min()))
        if (~ok).any():
            min_inviavel = min(min_inviavel, float(E[~ok].min()))

        # junta com as menores já guardadas e mantém as n_baixos menores
        k = min(n_baixos, E.size)
        sel = np.argpartition(E, k - 1)[:k]
        cand_E = np.concatenate([baixos_E, E[sel]])
        cand_i = np.concatenate([baixos_idx, idx[sel]])
        cand_o = np.concatenate([baixos_ok, ok[sel]])
        ordem = np.argsort(cand_E, kind="stable")[:n_baixos]
        baixos_E, baixos_idx, baixos_ok = cand_E[ordem], cand_i[ordem], cand_o[ordem]

    E0 = float(baixos_E[0])
    fund = baixos_E <= E0 + tol
    return {
        "dimensao": int(total),
        "tempo_s": time.perf_counter() - t0,
        "E0": E0,
        "n_viaveis": n_viaveis,
        "min_viavel": float(min_viavel),
        "min_inviavel": float(min_inviavel),
        "fundamentais_idx": baixos_idx[fund].tolist(),
        "fundamentais_todos_viaveis": bool(baixos_ok[fund].all()),
        # se todas as n_baixos guardadas forem fundamentais, a degenerescência pode ser maior
        "degenerescencia_truncada": bool(fund.all() and total > n_baixos),
        "baixos_E": baixos_E.tolist(),
        "baixos_viavel": baixos_ok.tolist(),
    }
