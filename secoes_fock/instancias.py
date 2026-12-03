"""Geração e leitura de instâncias (depósito V_0 na origem, cidades V_1..V_C)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Optional

import numpy as np

FOLGA_CAPACIDADE = 1.2  # mesma regra da Seção 3.3 (capacidade_por_demanda)


@dataclass
class Instancia:
    n_vertices: int                 # N (depósito + cidades)
    n_veiculos: int                 # K
    seed: int
    coords: List[List[float]]       # N x 2, linha 0 = depósito
    demandas: List[int]             # tamanho N, demandas[0] = 0
    capacidades: Optional[List[int]] = None  # tamanho K (None quando K = 1)
    origem: str = "gerada"
    dist: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        xy = np.asarray(self.coords, dtype=float)
        diff = xy[:, None, :] - xy[None, :, :]
        self.dist = np.sqrt((diff ** 2).sum(-1))

    @property
    def n_cidades(self) -> int:
        return self.n_vertices - 1

    @property
    def c_max(self) -> float:
        return float(self.dist.max())

    def para_dict(self) -> dict:
        d = asdict(self)
        d.pop("dist")
        d["dist"] = self.dist.round(6).tolist()
        return d


def gerar_instancia(n_vertices: int, n_veiculos: int = 1, seed: int = 42,
                    capacidade: str = "auto") -> Instancia:
    """Coordenadas uniformes em [-10, 10]^2, depósito em (0, 0), demandas inteiras
    em [1, 5] e distância euclidiana.

    capacidade = "auto": Q = ceil(FOLGA * demanda_total / K), igual para todos.
    Para K = 1 a capacidade não é usada.
    """
    rng = np.random.default_rng(seed)
    C = n_vertices - 1
    xy = rng.uniform(-10.0, 10.0, size=(C, 2))
    coords = [[0.0, 0.0]] + xy.round(2).tolist()
    demandas = [0] + rng.integers(1, 6, size=C).tolist()
    caps = None
    if n_veiculos > 1:
        if capacidade != "auto":
            raise ValueError("Só a regra 'auto' está implementada aqui.")
        Q = math.ceil(FOLGA_CAPACIDADE * sum(demandas) / n_veiculos)
        caps = [int(Q)] * n_veiculos
    return Instancia(n_vertices, n_veiculos, seed, coords, demandas, caps)


def carregar_instancia(caminho: Path) -> Instancia:
    """Lê uma instância salva em JSON (por exemplo, exportada da Seção 3.3).

    Campos obrigatórios: n_vertices, n_veiculos, seed, coords, demandas;
    opcional: capacidades.
    """
    with open(caminho, "r", encoding="utf-8") as f:
        d = json.load(f)
    return Instancia(int(d["n_vertices"]), int(d["n_veiculos"]), int(d.get("seed", -1)),
                     d["coords"], [int(x) for x in d["demandas"]],
                     d.get("capacidades"), origem=str(caminho))
