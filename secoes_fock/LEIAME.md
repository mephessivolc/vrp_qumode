# secoes_fock — Fase 1: as três modelagens refeitas

Todas usam solução exata, sem VQE, em NumPy e SciPy; não há QuTiP. As instâncias vão de C = 3 a 8 cidades, sem contar o depósito V₀, com semente 42. Para um mesmo C, as três modelagens usam o mesmo grafo. Casos acima do limite de dimensão ficam na tabela como `pulado`.

| | Modelagem | Modos | Corte | Hamiltoniano |
|---|---|---|---|---|
| 1 | QUBO one-hot, poço duplo em x̂ (ħ = 1) | C² (cidade × posição) | d (varrido) | Não diagonal: autovalor por Lanczos (`eigsh`) |
| 2 | TSP por níveis de Fock | C (uma por cidade) | C | Diagonal: varredura de todas as configurações |
| 3 | VRP por níveis de Fock (corte aumentado) | C | C·K | Diagonal: varredura de todas as configurações |

## Como rodar
1. Copie `secoes_fock/` para a raiz do projeto, ao lado de `path.py` e `exp_run.py`.
2. Cole o conteúdo de `bloco_exp_run.py` no `exp_run.py`.
3. Os casos e os limites ficam em `CONFIG_M1`, `CONFIG_M2` e `CONFIG_M3`, no `experimentos.py`.

## Viabilidade esperada
| C | Modelagem 1 | Modelagem 2 | Modelagem 3 (K = 2) |
|---|---|---|---|
| 3 | d = 3 a 6 (2·10⁴ a 10⁷) | 27 | 216 |
| 4 | d = 3: 4,3·10⁷ (horas) | 256 | 4 096 |
| 5 | pulado | 3 125 | 10⁵ |
| 6 | pulado | 46 656 | 3·10⁶ |
| 7 | pulado | 823 543 | 1,1·10⁸ (minutos) |
| 8 | pulado | 1,7·10⁷ | 4,3·10⁹ (horas) |

## Modelagem 1: o que é calculado
- **Truncagem.** Os operadores locais x̂, x̂², ((x̂′)² − 1)² e p̂² são calculados com 6 níveis a mais e só depois truncados em d.
- **Aplicação de H.** H é aplicado por contração tensorial, sem montar a matriz, e o fundamental sai pelo `eigsh`.
- **Diagnóstico por termo.** O valor esperado de cada termo do Hamiltoniano no fundamental (custo, poço duplo, penalidades, cinético) entra na discussão.
- **Decodificação.** Mede-se o sinal de x̂′ em cada modo, na base de autovetores da x̂′ truncada. Isso dá a distribuição sobre as 2^(C²) configurações binárias, de onde saem:
  - P(válida) e P(ótima), com P(ótima) comparada ao acaso;
  - a configuração mais provável.
- **`conferencia_classica`** (C ≤ 4). Avalia o mesmo polinômio nos pontos binários. O mínimo tem de ser C*, o que confere o custo e as penalidades independentemente da parte quântica.
- **E₀ contra o corte.** A figura mostra o efeito da truncagem. E₀ não é igual a C*, porque há energia de ponto zero e termo cinético. A comparação com a força bruta é feita pela solução decodificada.

## Modelagens 2 e 3: o que é verificado
- **`E0_igual_C_otimo`, `fundamentais_todos_viaveis` e `rotas_fundamentais_otimas`.** São a afirmação de que o fundamental codifica a rota ótima.
- **`n_viaveis_igual_forca_bruta`.** O número de configurações viáveis tem de bater com a contagem independente da força bruta.
- **`separacao_inviavel`.** É a menor energia inviável menos C*, e deve ser maior que zero.
- **`conferencia_operador`** (dimensões pequenas). Monta H literalmente pelas equações (projetores e produto tensorial) e compara com a energia vetorizada.

## Saídas (PathManager), uma pasta por modelagem
- `tabela_modeloX.csv` e `instancias.csv`.
- `runs/<caso>.json`: o resultado completo de cada caso.
- Figuras da modelagem 1: `prob_<caso>.png` (configurações mais prováveis), `rota_<caso>.png` e `energia_vs_corte_C3.png`.
- Figuras das modelagens 2 e 3: `espectro_<caso>.png` e `rota_<caso>.png`. A modelagem 2 gera também `dimensoes.png`.

## Penalidades
- **Modelagem 1:** U = (C+1)·c_max e α = β = γ = U + 1, com massa m = 1. Podem ser alterados em `CONFIG_M1["parametros"]`.
- **Modelagens 2 e 3:** U = (C+K)·c_max e λ_col = λ_gap = λ_cap = U + 1, com λ_cap = 0 quando K = 1.
