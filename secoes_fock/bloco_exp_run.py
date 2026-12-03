"""Trecho para colar no exp_run.py (na raiz do projeto, ao lado de path.py).

Copie a pasta secoes_fock/ para a raiz do projeto e acrescente ao exp_run.py:
"""

# ---------------------------------------------------------------------------
# Fase 1 — três modelagens refeitas (solução exata, sem VQE)
#   1: QUBO one-hot em qumodes, poço duplo em x̂ (ħ = 1)
#   2: TSP por níveis de Fock
#   3: VRP por níveis de Fock (corte aumentado, K = 2)
# ---------------------------------------------------------------------------
from secoes_fock.experimentos import rodar_modelo1, rodar_modelo2, rodar_modelo3

MODELAGENS_FASE1 = [2, 3, 1]     # ordem de execução; a 1 é a mais lenta

# Ajustes opcionais (sem nada, usa CONFIG_M1/M2/M3 de experimentos.py):
AJUSTE_M1 = {}                   # ex.: {"casos": [(3, 3), (3, 4)]}
AJUSTE_M2 = {}                   # ex.: {"cidades": [3, 4, 5]}
AJUSTE_M3 = {}                   # ex.: {"cidades": [3, 4, 5, 6, 7]}  (C = 8 leva horas)

for _m in MODELAGENS_FASE1:
    if _m == 1:
        rodar_modelo1(AJUSTE_M1)
    elif _m == 2:
        rodar_modelo2(AJUSTE_M2)
    elif _m == 3:
        rodar_modelo3(AJUSTE_M3)
