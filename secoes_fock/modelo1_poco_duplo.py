"""Fase 1, modelagem 1 — TSP one-hot em qumodes com poço duplo em x̂ (ħ = 1).

Construção da Metodologia, com o depósito V_0 fixo fora dos modos (mesma convenção
das modelagens 2 e 3): um qumode por par (cidade i, posição k), i, k = 1..C,
logo C² modos. Índice do modo: m = (i−1)·C + (k−1).

    x̂_{i,k} = (1 + x̂'_{i,k}) / 2,   x̂' = (a + a†)/√2,   p̂ = i(a† − a)/√2      (ħ = 1)

    H = Σ_i d_{0i} x̂_{i,1} + Σ_{k=1}^{C−1} Σ_{i≠j} d_ij x̂_{i,k} x̂_{j,k+1} + Σ_i d_{i0} x̂_{i,C}
      + α Σ_{i,k} ((x̂'_{i,k})² − 1)²
      + β Σ_i (Σ_k x̂_{i,k} − 1)²
      + γ Σ_k (Σ_i x̂_{i,k} − 1)²
      + Σ_{i,k} p̂²_{i,k} / 2m

H NÃO é diagonal na base de Fock. Truncagem em d níveis por modo: os operadores
locais (x̂, x̂², poço, p̂²) são calculados num espaço com `PAD` níveis a mais e só
então truncados, para que as potências não herdem o erro do último nível.

H é aplicado como operador linear (contração tensorial modo a modo), sem montar a
matriz: a memória fica no tamanho de alguns vetores de estado.

Decodificação: "medição" do sinal de x̂' em cada modo, aproximada pela base de
autovetores da x̂' truncada. Dá a distribuição sobre as 2^(C²) configurações
binárias; x̂' > 0 ⟺ x = 1 (autovalor zero, para d ímpar, conta como x = 0).
"""
from __future__ import annotations

import itertools
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

HBAR = 1.0
PAD = 6


# ------------------------------------------------------------ operadores locais
def operadores_locais(d: int, massa: float) -> Dict[str, np.ndarray]:
    D = d + PAD
    a = np.diag(np.sqrt(np.arange(1, D)), 1)
    xl = np.sqrt(HBAR / 2.0) * (a + a.T)                  # x̂'
    p2 = -(HBAR / 2.0) * (a.T - a) @ (a.T - a)            # p̂² (real)
    I = np.eye(D)
    X = 0.5 * (I + xl)                                    # x̂ = (1 + x̂')/2
    W = (xl @ xl - I) @ (xl @ xl - I)                     # ((x̂')² − 1)²
    T = lambda M: M[:d, :d].copy()
    return {"X": T(X), "X2": T(X @ X), "W": T(W), "K": T(p2) / (2.0 * massa),
            "xl": T(xl)}


def parametros_padrao(dist: np.ndarray) -> Dict[str, float]:
    """U = (C+1)·c_max: um ciclo com depósito percorre C+1 arestas."""
    C = len(dist) - 1
    U = (C + 1) * float(dist.max())
    return {"U": U, "alpha": U + 1.0, "beta": U + 1.0, "gamma": U + 1.0, "massa": 1.0}


def _modo(i: int, k: int, C: int) -> int:     # i, k a partir de 1
    return (i - 1) * C + (k - 1)


def coeficientes(dist: np.ndarray, p: Dict[str, float]) -> Dict:
    """Decompõe H em termos de um modo e de dois modos (todos com o fator x̂ = X).

    Retorna, por componente: termos lineares c_m X_m, quadráticos locais c_m X²_m,
    produtos c_{mn} X_m X_n e constante; mais α W e K (cinético) em todos os modos.
    """
    D = np.asarray(dist, dtype=float)
    C = len(D) - 1
    comp = {}

    # custo
    lin, par = {}, {}
    for i in range(1, C + 1):
        lin[_modo(i, 1, C)] = lin.get(_modo(i, 1, C), 0.0) + D[0, i]
        lin[_modo(i, C, C)] = lin.get(_modo(i, C, C), 0.0) + D[i, 0]
    for k in range(1, C):
        for i in range(1, C + 1):
            for j in range(1, C + 1):
                if i != j:
                    m, n = _modo(i, k, C), _modo(j, k + 1, C)
                    par[(m, n)] = par.get((m, n), 0.0) + D[i, j]
    comp["custo"] = {"lin": lin, "quad": {}, "par": par, "const": 0.0}

    # (Σ_s X_s − 1)² = Σ X_s² + 2 Σ_{s<t} X_s X_t − 2 Σ X_s + 1
    def quadrado(grupos: List[List[int]], peso: float) -> Dict:
        lin, quad, par, const = {}, {}, {}, 0.0
        for g in grupos:
            for s in g:
                quad[s] = quad.get(s, 0.0) + peso
                lin[s] = lin.get(s, 0.0) - 2.0 * peso
            for s, t in itertools.combinations(g, 2):
                par[(s, t)] = par.get((s, t), 0.0) + 2.0 * peso
            const += peso
        return {"lin": lin, "quad": quad, "par": par, "const": const}

    linhas = [[_modo(i, k, C) for k in range(1, C + 1)] for i in range(1, C + 1)]
    colunas = [[_modo(i, k, C) for i in range(1, C + 1)] for k in range(1, C + 1)]
    comp["cidade_uma_vez"] = quadrado(linhas, p["beta"])
    comp["posicao_uma_cidade"] = quadrado(colunas, p["gamma"])
    return comp


# ------------------------------------------------------------ aplicação de H
def _aplica(op: np.ndarray, psi: np.ndarray, m: int) -> np.ndarray:
    return np.moveaxis(np.tensordot(op, psi, axes=([1], [m])), 0, m)


class Hamiltoniano:
    def __init__(self, dist: np.ndarray, d: int, p: Dict[str, float]):
        self.C = len(dist) - 1
        self.M = self.C ** 2
        self.d = d
        self.dim = d ** self.M
        self.p = p
        self.loc = operadores_locais(d, p["massa"])
        self.comp = coeficientes(dist, p)
        # operador local somado por modo (tudo o que age em um só modo)
        self.local = [np.zeros((d, d)) for _ in range(self.M)]
        for m in range(self.M):
            self.local[m] += p["alpha"] * self.loc["W"] + self.loc["K"]
        self.const = 0.0
        self.pares: Dict[Tuple[int, int], float] = {}
        for c in self.comp.values():
            for m, v in c["lin"].items():
                self.local[m] += v * self.loc["X"]
            for m, v in c["quad"].items():
                self.local[m] += v * self.loc["X2"]
            for mn, v in c["par"].items():
                self.pares[mn] = self.pares.get(mn, 0.0) + v
            self.const += c["const"]

    def matvec(self, v: np.ndarray) -> np.ndarray:
        psi = v.reshape((self.d,) * self.M)
        out = self.const * psi
        for m in range(self.M):
            out = out + _aplica(self.local[m], psi, m)
        Xpsi = [_aplica(self.loc["X"], psi, m) for m in range(self.M)]
        for (m, n), c in self.pares.items():
            out = out + c * _aplica(self.loc["X"], Xpsi[m], n)
        return out.reshape(-1)

    def operador(self) -> LinearOperator:
        return LinearOperator((self.dim, self.dim), matvec=self.matvec, dtype=float)

    # valores esperados por componente (diagnóstico para a discussão)
    def componentes(self, v: np.ndarray) -> Dict[str, float]:
        psi = v.reshape((self.d,) * self.M)
        ev = lambda op, m: float(np.vdot(psi, _aplica(op, psi, m)))
        Xpsi = [_aplica(self.loc["X"], psi, m) for m in range(self.M)]
        res = {"poco_duplo": self.p["alpha"] * sum(ev(self.loc["W"], m) for m in range(self.M)),
               "cinetico": sum(ev(self.loc["K"], m) for m in range(self.M))}
        for nome, c in self.comp.items():
            e = c["const"]
            e += sum(v_ * ev(self.loc["X"], m) for m, v_ in c["lin"].items())
            e += sum(v_ * ev(self.loc["X2"], m) for m, v_ in c["quad"].items())
            e += sum(v_ * float(np.vdot(psi, _aplica(self.loc["X"], Xpsi[m], n)))
                     for (m, n), v_ in c["par"].items())
            res[nome] = e
        return res

    def esperanca_x(self, v: np.ndarray) -> np.ndarray:
        psi = v.reshape((self.d,) * self.M)
        xs = [float(np.vdot(psi, _aplica(self.loc["X"], psi, m))) for m in range(self.M)]
        return np.array(xs).reshape(self.C, self.C)     # [cidade, posição]


def fundamental(H: Hamiltoniano, n_autovalores: int = 3) -> Dict:
    t0 = time.perf_counter()
    if H.dim <= 3000:
        Hm = np.column_stack([H.matvec(e) for e in np.eye(H.dim)])
        w, V = np.linalg.eigh(0.5 * (Hm + Hm.T))
    else:
        v0 = np.ones(H.dim) / np.sqrt(H.dim)            # determinístico
        w, V = eigsh(H.operador(), k=n_autovalores, which="SA", v0=v0, tol=1e-9)
        o = np.argsort(w)
        w, V = w[o], V[:, o]
    return {"energias": w[:n_autovalores].tolist(), "psi": V[:, 0],
            "tempo_s": time.perf_counter() - t0}


# ------------------------------------------------------------ decodificação
def distribuicao_binaria(H: Hamiltoniano, psi_vec: np.ndarray) -> np.ndarray:
    """P(b), b ∈ {0,1}^M, com b_m = 1 ⟺ x̂'_m > 0 (base de autovetores da x̂' truncada)."""
    ev, U = np.linalg.eigh(H.loc["xl"])
    sinal = (ev > 1e-12).astype(int)                     # índice do autovetor -> bit
    phi = psi_vec.reshape((H.d,) * H.M)
    for m in range(H.M):
        phi = _aplica(U.T, phi, m)
    prob = phi ** 2
    # soma, em cada modo, os autovetores com o mesmo bit
    S = np.zeros((2, H.d))
    S[sinal, np.arange(H.d)] = 1.0
    for m in range(H.M):
        prob = _aplica(S, prob, m)
    return prob.reshape(-1)                              # tamanho 2^M, modo 0 mais significativo


def bits_para_matriz(b: int, C: int) -> np.ndarray:
    M = C * C
    bits = [(b >> (M - 1 - m)) & 1 for m in range(M)]
    return np.array(bits).reshape(C, C)                  # [cidade, posição]


def matriz_para_rota(X: np.ndarray):
    C = X.shape[0]
    if not (np.all(X.sum(0) == 1) and np.all(X.sum(1) == 1)):
        return None
    return [int(np.argmax(X[:, k])) + 1 for k in range(C)]


# ------------------------------------------------------------ conferência clássica
def potencial_classico(dist: np.ndarray, p: Dict[str, float]) -> Dict:
    """Avalia o mesmo polinômio de H nos pontos binários x ∈ {0,1}^(C²) (x̂' = ±1,
    poço duplo nulo, sem termo cinético). O mínimo tem de ser C* na rota ótima:
    confere custo e penalidades independentemente da parte quântica."""
    D = np.asarray(dist, dtype=float)
    C = len(D) - 1
    melhor, arg = np.inf, []
    for b in range(2 ** (C * C)):
        X = bits_para_matriz(b, C).astype(float)
        c = sum(D[0, i + 1] * X[i, 0] + D[i + 1, 0] * X[i, C - 1] for i in range(C))
        for k in range(C - 1):
            c += X[:, k] @ D[1:, 1:] @ X[:, k + 1]
        c += p["beta"] * ((X.sum(1) - 1) ** 2).sum() + p["gamma"] * ((X.sum(0) - 1) ** 2).sum()
        if c < melhor - 1e-9:
            melhor, arg = c, [b]
        elif abs(c - melhor) <= 1e-9:
            arg.append(b)
    return {"minimo": float(melhor), "rotas": [matriz_para_rota(bits_para_matriz(b, C)) for b in arg]}
