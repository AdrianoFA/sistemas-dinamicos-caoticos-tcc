"""
comparacao_sistemas_caoticos_final.py

Comparação direta entre quatro configurações de referência para
Lorenz, Rössler e Chua.

Não há mais varredura automática de parâmetros. Os valores são
definidos explicitamente na seção "CASOS DE REFERÊNCIA".

Para cada sistema são simulados 4 casos, sendo que para Lorenz e Rössler temos:
    - Caso regular 1
    - Caso regular 2
    - Caso próximo da transição
    - Caso caótico
Por seu comportamento diferenciado, temos para Chua os seguintes casos:
    - Caso caótico clássico
    - Caso recorrente 1
    - Caso caótico
    - Caso recorrente 2

O programa:
    1. Integra os sistemas com RK4;
    2. descarta o transiente para as análises que exigem isso;
    3. calcula os três expoentes de Lyapunov pelo método tangente + QR;
    4. exibe os resultados de UM sistema por vez;
    5. para cada sistema, cria três figuras gerais (uma por variável,
       com os quatro casos sobrepostos) e três figuras detalhadas
       (uma por variável, com os quatro casos empilhados em 4 x 1);
    6. gera espaços de fase 3D e seções de Poincaré;
    7. cria diagnósticos de convergência (Lorenz) e retorno (Rössler),
       com escala ampla para mostrar a concentração dos retornos em Rössler c=2;
    8. gera tabelas-figura com tempos de estabilidade/convergência;
    9. imprime uma tabela-resumo com os três expoentes.

Feche as janelas de gráficos de um sistema para que o programa passe
para o próximo sistema.

IMPORTANTE:
Os casos foram escolhidos como configurações de referência,
e não por uma busca automática. A classificação final deve ser
confirmada pelo lambda_1 e pelos gráficos obtidos numericamente.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


# ==========================================================
# CONFIGURAÇÕES GERAIS
# ==========================================================

# Passo de integração temporal utilizado no método RK4
DT = 0.01

# Renormalização da distância entre as trajetórias
RENORM_STEPS = 10

# Habilite apenas os sistemas que deseja simular.
SISTEMAS_ATIVOS = {
    'Lorenz': True,
    'Rössler': True,
    'Chua': True,
}

# True = janelas personalizadas de JANELAS; False = intervalo completo [0, T_TOTAL].
# Afeta somente a visualização, inclusive Poincaré, equilíbrio e periodicidade.
USAR_JANELAS_VISUALIZACAO = True

# Exportação automática (arquivos de mesmo nome são substituídos).
SALVAR_FIGURAS = True
EXIBIR_FIGURAS = True
FORMATO_FIGURAS = 'png'
DPI_FIGURAS = 300
PASTA_FIGURAS = 'figuras'  # caminho relativo à pasta deste programa

# False = omite o título geral dentro da imagem; o título fica no TCC.
# Mantém títulos dos painéis individuais para identificar parâmetros e cortes.
EXIBIR_TITULOS_GERAIS = True

# Tempo total da simulação
T_TOTAL = 1000.0  # ajustado por run_system() para cada sistema

# Tempo descartado como transiente
T_TRANSIENT = 150.0  # ajustado por run_system() para cada sistema

TEMPOS = {
    'Lorenz': {'total': 1000.0, 'transiente': 50.0},
    'Rössler': {'total': 1000.0, 'transiente': 150.0},
    'Chua': {'total': 1000.0, 'transiente': 50.0},
}


# Janelas configuráveis; alteram a EXIBIÇÃO, não a integração nem os diagnósticos.
# "geral": intervalo usado nas 3 figuras de sobreposição dos 4 casos.
# "individuais": um intervalo por caso (na ordem das listas *_CASES),
#               nos painéis 4x1; None usa "geral".
# "fase": janela dos atratores 3D, para os casos 1 a 4; None usa o
#         comportamento padrão: Lorenz 1-3 (0, janela geral), demais
#         (transiente, fim da janela especificada).
# "poincare", "equilibrio" (Lorenz) e "periodicidade" (Rössler e Chua):
# uma janela por caso; None usa [0, T_TOTAL].
# Os filtros de transiente originais são mantidos.


JANELAS = {
    'Lorenz': {
        'geral': (0.0, 100.0),
        'individuais': [(0.0, 100.0)] * 4,
        'fase': [(0.0, 100.0), (0.0, 100.0), (0.0, 100.0), (50.0, 100.0)],
        'poincare': [(0.0, 100.0), (0.0, 100.0), (0.0, 100.0), (50.0, 100.0)],
        'equilibrio': [(0.0, 100.0)] * 4,
    },
    'Rössler': {
        'geral': (0.0, 500.0),
        'individuais': [(0.0, 500.0)] * 4,
        'fase': [(150.0, 500.0)] * 4,
        'poincare': [(150.0, 500.0)] * 4,
        'periodicidade': [(0.0, 500.0)] * 4,
    },
    'Chua': {
        'geral': (0.0, 200.0),
        'individuais': [(0.0, 200.0)] * 4,
        'fase': [(50.0, 200.0)] * 4,
        'poincare': [(50.0, 200.0)] * 4,
        'periodicidade': [(0.0, 200.0)] * 4,
    },
}


def intervalo_visualizacao(name, tipo='geral', indice=None):
    """Obtém janela válida de tempo, sem modificar os dados simulados."""
    if not USAR_JANELAS_VISUALIZACAO:
        return (0.0, TEMPOS[name]['total'])
    cfg = JANELAS[name]
    if tipo == 'geral':
        intervalo = cfg['geral']
    else:
        intervalo = cfg[tipo][indice]
        if intervalo is None:
            intervalo = (0.0, TEMPOS[name]['total']) if tipo in ('poincare', 'equilibrio', 'periodicidade') else cfg['geral']
    inicio, fim = map(float, intervalo)
    if not 0 <= inicio < fim <= TEMPOS[name]['total']:
        raise ValueError(f'Janela inválida para {name}: {intervalo}')
    return inicio, fim


def amostra_janela(time, trajectory, intervalo):
    """Seleciona dados para DESENHAR; análises usam dados integrais."""
    a, b = intervalo
    mask = (time >= a) & (time <= b)
    return time[mask], trajectory[mask]


# ==========================================================
# CASOS DE REFERÊNCIA
# ==========================================================
#
# A ideia agora é NÃO deixar a varredura escolher os casos.
# Os parâmetros são definidos previamente para facilitar a
# reprodução de configurações usadas em estudos da literatura.
#
# Lorenz:
#   sigma = 10
#   beta  = 8/3
#   rho   = parâmetro de controle
#
# Rössler:
#   a = b = 0.2
#   c = parâmetro de controle
#
# Chua:
#   alpha = 15.6
#   m0 = -8/7
#   m1 = -5/7
#   beta = parâmetro de controle
#
# ----------------------------------------------------------
# Lorenz
# ----------------------------------------------------------

LORENZ_SIGMA = 10.0
LORENZ_BETA = 8.0 / 3.0

LORENZ_CASES = [
    ("Regular 1", 10.0),
    ("Regular 2", 15.0),
    ("Próximo da transição", 20.0),
    ("Caótico", 28.0),
]

# ----------------------------------------------------------
# Rössler
# ----------------------------------------------------------

ROSS_A = 0.2
ROSS_B = 0.2

ROSS_CASES = [
    ("Regular 1", 2.0),
    ("Regular 2", 3.7),
    ("Próximo da transição", 4.1),
    ("Caótico", 5.7),
]

# ----------------------------------------------------------
# Chua
# ----------------------------------------------------------

CHUA_ALPHA = 15.6
CHUA_M0 = -8.0 / 7.0
CHUA_M1 = -5.0 / 7.0

# Candidatos da análise recente; classificação a confirmar com os diagnósticos.
CHUA_CASES = [
    ("Caótico clássico", 28.0),
    ("Recorrente 1", 29.4),
    ("Caótico", 30.2),
    ("Recorrente 2", 32.8),
]


# ==========================================================
# CONDIÇÕES INICIAIS
# ==========================================================

LORENZ_INITIAL = np.array(
    [0.0, 1.0, 20.0],
    dtype=float
)

ROSS_INITIAL = np.array(
    [0.1, 0.1, 0.1],
    dtype=float
)

CHUA_INITIAL = np.array(
    [0.1, 0.0, 0.0],
    dtype=float
)


# ==========================================================
# EQUAÇÕES
# ==========================================================

def lorenz(state, rho):
    x, y, z = state

    dx = LORENZ_SIGMA * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - LORENZ_BETA * z

    return np.array([dx, dy, dz], dtype=float)


def rossler(state, c):
    x, y, z = state

    dx = -y - z
    dy = x + ROSS_A * y
    dz = ROSS_B + z * (x - c)

    return np.array([dx, dy, dz], dtype=float)


def chua_f(x):
    return (
        CHUA_M1 * x
        + 0.5
        * (CHUA_M0 - CHUA_M1)
        * (abs(x + 1.0) - abs(x - 1.0))
    )


def chua(state, beta):
    x, y, z = state

    dx = CHUA_ALPHA * (y - x - chua_f(x))
    dy = x - y + z
    dz = -beta * y

    return np.array([dx, dy, dz], dtype=float)


# ==========================================================
# RK4
# ==========================================================

def rk4_step(state, parameter, system_function):

    k1 = system_function(state, parameter)

    k2 = system_function(
        state + 0.5 * DT * k1,
        parameter
    )

    k3 = system_function(
        state + 0.5 * DT * k2,
        parameter
    )

    k4 = system_function(
        state + DT * k3,
        parameter
    )

    return state + (DT / 6.0) * (
        k1 + 2.0 * k2 + 2.0 * k3 + k4
    )


# ==========================================================
# SIMULAÇÃO
# ==========================================================

def simulate(
    system_function,
    initial_state,
    parameter
):
    n_steps = int(T_TOTAL / DT)

    state = initial_state.copy()

    trajectory = np.zeros(
        (n_steps + 1, 3),
        dtype=float
    )

    trajectory[0] = state

    for i in range(1, n_steps + 1):

        state = rk4_step(
            state,
            parameter,
            system_function
        )

        trajectory[i] = state

    time = np.arange(
        n_steps + 1
    ) * DT

    return time, trajectory


# ==========================================================
# ESPECTRO DE LYAPUNOV (3 EXPOENTES) PELO MÉTODO QR
# ==========================================================

def jacobian_lorenz(state, rho):
    x, y, z = state
    return np.array([
        [-LORENZ_SIGMA, LORENZ_SIGMA, 0.0],
        [rho-z, -1.0, -x],
        [y, x, -LORENZ_BETA]
    ], dtype=float)


def jacobian_rossler(state, c):
    x, y, z = state
    return np.array([
        [0.0, -1.0, -1.0],
        [1.0, ROSS_A, 0.0],
        [z, 0.0, x-c]
    ], dtype=float)


def chua_f_slope(x):
    # Derivada da função não linear por trechos.
    return CHUA_M0 if abs(x) < 1.0 else CHUA_M1


def jacobian_chua(state, beta):
    x, y, z = state
    return np.array([
        [CHUA_ALPHA * (-1.0-chua_f_slope(x)), CHUA_ALPHA, 0.0],
        [1.0, -1.0, 1.0],
        [0.0, -beta, 0.0]
    ], dtype=float)


def augmented_derivative(state, vectors, parameter, system_function, jacobian_function):
    return system_function(state, parameter), jacobian_function(state, parameter) @ vectors


def rk4_augmented(state, vectors, parameter, system_function, jacobian_function):
    k1x, k1v = augmented_derivative(state, vectors, parameter, system_function, jacobian_function)
    k2x, k2v = augmented_derivative(state + DT*k1x/2, vectors + DT*k1v/2, parameter, system_function, jacobian_function)
    k3x, k3v = augmented_derivative(state + DT*k2x/2, vectors + DT*k2v/2, parameter, system_function, jacobian_function)
    k4x, k4v = augmented_derivative(state + DT*k3x, vectors + DT*k3v, parameter, system_function, jacobian_function)
    new_state = state + DT*(k1x + 2*k2x + 2*k3x + k4x)/6
    new_vectors = vectors + DT*(k1v + 2*k2v + 2*k3v + k4v)/6
    return new_state, new_vectors


def lyapunov_spectrum(system_function, jacobian_function, initial_state, parameter):
    """Estima lambda_1 >= lambda_2 >= lambda_3 via evolução tangente + QR."""
    state = initial_state.copy()
    vectors = np.eye(3)
    total_steps = int(T_TOTAL / DT)
    transient_steps = int(T_TRANSIENT / DT)
    sums = np.zeros(3)
    elapsed = 0.0

    for step in range(total_steps):
        state, vectors = rk4_augmented(state, vectors, parameter, system_function, jacobian_function)
        if step < transient_steps:
            if (step + 1) % RENORM_STEPS == 0:
                vectors, _ = np.linalg.qr(vectors)
            continue
        if (step - transient_steps + 1) % RENORM_STEPS == 0:
            vectors, r = np.linalg.qr(vectors)
            diagonal = np.abs(np.diag(r))
            diagonal = np.maximum(diagonal, np.finfo(float).tiny)
            sums += np.log(diagonal)
            elapsed += RENORM_STEPS * DT

    if elapsed == 0:
        return np.full(3, np.nan)
    values = sums / elapsed
    return np.sort(values)[::-1]


# ==========================================================
# SEÇÕES DE POINCARÉ
# ==========================================================
# Cada sistema usa níveis escolhidos de acordo com a escala típica das
# suas trajetórias. Cada figura contém 15 painéis: cinco cortes yz,
# cinco xz e cinco xy, organizados em três colunas como no gráfico antigo
# de Lorenz. Os pontos são coloridos por caso/parâmetro.

POINCARE_LEVELS = {
    'Lorenz': {
        'x': [-10, -5, 0, 5, 10],
        'y': [-10, -5, 0, 5, 10],
        'z': [5, 10, 15, 20, 25],
    },
    'Rössler': {
        'x': [-6, -3, 0, 3, 6],
        'y': [-6, -3, 0, 3, 6],
        'z': [1, 2, 4, 8, 12],
    },
    'Chua': {
        'x': [-2, -1, 0, 1, 2],
        'y': [-0.3, -0.15, 0, 0.15, 0.3],
        'z': [-3, -1.5, 0, 1.5, 3],
    },
}

# Controle de exibição das figuras de Poincaré.
# modo = 'todas'  -> usa todos os cortes definidos em POINCARE_LEVELS.
# modo = 'uma'    -> exibe apenas a seção indicada em 'secao'.
# secao = (plano, valor_fixo), onde plano é 'yz', 'xz' ou 'xy'.
# Exemplos:
#   ('yz', 5)  -> plano yz com x = 5
#   ('xz', 5)  -> plano xz com y = 5
#   ('xy', 10) -> plano xy com z = 10
POINCARE_EXIBICAO = {
    'Lorenz':  {'modo': 'todas', 'secao': ('yz', 5)},
    'Rössler': {'modo': 'todas', 'secao': ('yz', 0)},
    'Chua':    {'modo': 'todas', 'secao': ('yz', 1)},
}

# Paleta de quatro casos: inspirada na Okabe-Ito, com roxo no lugar do preto.
# A mesma identidade visual é usada nos três sistemas.
CASE_COLORS = ['#0072B2', '#D55E00', '#009E73', '#884EA0']
# Traços contínuos e finos, como na versão anterior.
CASE_LINESTYLES = ['-'] * 4
CASE_LINEWIDTHS = [0.85] * 4
CASE_ALPHA = 0.92

# Símbolos matemáticos dos parâmetros usados nas figuras.
SIMBOLOS_PARAMETROS = {
    'Lorenz': r'$\rho$',
    'Rössler': r'$c$',
    'Chua': r'$\beta$',
}

PERIODIC_RETURN_K = {
    'Rössler': {2.0: 1, 3.7: 2, 4.1: 4},
    'Chua': {29.4: 7, 32.8: 6},
}


def obter_planos_poincare(name):
    """Retorna a lista de cortes a desenhar conforme a configuração do sistema."""
    levels = POINCARE_LEVELS[name]
    config = POINCARE_EXIBICAO.get(name, {'modo': 'todas'})
    mode = str(config.get('modo', 'todas')).strip().lower()

    full_specs = [
        ('yz', 0, levels['x'], (1, 2), 'y', 'z', 'x'),
        ('xz', 1, levels['y'], (0, 2), 'x', 'z', 'y'),
        ('xy', 2, levels['z'], (0, 1), 'x', 'y', 'z'),
    ]

    if mode == 'todas':
        return full_specs

    if mode != 'uma':
        raise ValueError(
            f"Modo de exibição de Poincaré inválido para {name}: {config.get('modo')}"
        )

    secao = config.get('secao')
    if not (isinstance(secao, (list, tuple)) and len(secao) == 2):
        raise ValueError(
            f"A seção de Poincaré escolhida para {name} deve ter o formato (plano, valor)."
        )
    plane_name, level = secao
    plane_name = str(plane_name).strip().lower()

    mapping = {
        'yz': ('yz', 0, levels['x'], (1, 2), 'y', 'z', 'x'),
        'xz': ('xz', 1, levels['y'], (0, 2), 'x', 'z', 'y'),
        'xy': ('xy', 2, levels['z'], (0, 1), 'x', 'y', 'z'),
    }
    if plane_name not in mapping:
        raise ValueError(
            f"Plano inválido para {name}: {plane_name}. Use 'yz', 'xz' ou 'xy'."
        )

    plane = mapping[plane_name]
    allowed_levels = plane[2]
    if not any(np.isclose(level, allowed) for allowed in allowed_levels):
        raise ValueError(
            f"Nível {level} não está definido para o plano {plane_name} de {name}. "
            f"Valores disponíveis: {allowed_levels}"
        )
    return [(plane[0], plane[1], [float(level)], plane[3], plane[4], plane[5], plane[6])]


def crossing_points_window(trajectory, axis_index, level, start_index=0, end_index=None,
                           both_directions=False, return_times=False):
    """Interpola cruzamentos em uma janela [start_index, end_index)."""
    points = []
    times = []
    values = trajectory[:, axis_index]
    if end_index is None:
        end_index = len(trajectory) - 1
    start_index = max(0, int(start_index))
    end_index = min(int(end_index), len(trajectory) - 1)
    for i in range(start_index, end_index):
        a, b = values[i], values[i + 1]
        crossed_up = a < level <= b
        crossed_down = a > level >= b
        if crossed_up or (both_directions and crossed_down):
            denom = b - a
            fraction = 0.0 if denom == 0 else (level - a) / denom
            point = trajectory[i] + fraction * (trajectory[i + 1] - trajectory[i])
            points.append(point)
            times.append((i + fraction) * DT)
    points = np.asarray(points, dtype=float).reshape((-1, 3))
    if return_times:
        return points, np.asarray(times, dtype=float)
    return points


def crossing_points(trajectory, axis_index, level, transient_steps,
                    both_directions=False, return_times=False):
    """Interpola os cruzamentos do plano; por padrão, só os crescentes."""
    return crossing_points_window(
        trajectory, axis_index, level, start_index=transient_steps,
        end_index=None, both_directions=both_directions, return_times=return_times
    )


def plot_poincare(name, results):
    """Mostra seções de Poincaré: todas ou apenas uma, conforme configuração."""
    transient_steps = int(T_TRANSIENT / DT)
    plane_specs = obter_planos_poincare(name)
    ncols = len(plane_specs)
    nrows = max(len(spec[2]) for spec in plane_specs)

    if nrows == 1 and ncols == 1:
        fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.4))
        axes = np.array([[ax]], dtype=object)
    else:
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.3 * nrows), squeeze=False)

    for col, (plane_name, axis_index, plane_levels, displayed,
              xlabel, ylabel, fixed_name) in enumerate(plane_specs):
        for row in range(nrows):
            ax = axes[row, col]
            if row >= len(plane_levels):
                ax.axis('off')
                continue

            level = plane_levels[row]
            any_points = False
            for case_index, (case_name, parameter, time, trajectory, lambdas) in enumerate(results):
                color = CASE_COLORS[case_index % len(CASE_COLORS)]
                a, b = intervalo_visualizacao(name, 'poincare', case_index)
                pts, tempos = crossing_points_window(
                    trajectory, axis_index, level,
                    start_index=0 if name == 'Lorenz' else transient_steps,
                    return_times=True)
                vis = (tempos >= a) & (tempos <= b)
                if name == 'Lorenz':
                    grupos = [(vis & (tempos < transient_steps * DT), 8, 0.18),
                              (vis & (tempos >= transient_steps * DT), 9, 0.85)]
                else:
                    grupos = [(vis, 9, 0.8)]
                for mask, size, alpha in grupos:
                    if np.any(mask):
                        any_points = True
                        ax.scatter(pts[mask, displayed[0]], pts[mask, displayed[1]],
                                   s=size, color=color, alpha=alpha, rasterized=True)
                # Marca apenas o último cruzamento real, se estiver na janela.
                if len(pts) and np.any(vis) and vis[-1]:
                    last_crossing = pts[-1]
                    ax.scatter(last_crossing[displayed[0]], last_crossing[displayed[1]],
                               marker='^', s=45, color=color, edgecolors='black',
                               linewidths=0.5, zorder=4)
            ax.set_title(f'Plano {plane_name}, {fixed_name} = {level:g}', fontsize=10 if (nrows == 1 and ncols == 1) else 9)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.35)
            ax.tick_params(labelsize=9 if (nrows == 1 and ncols == 1) else 8)
            if not any_points:
                ax.text(0.5, 0.5, 'Sem cruzamentos', transform=ax.transAxes,
                        ha='center', va='center', fontsize=8, color='gray')

    from matplotlib.lines import Line2D
    parameter_symbol = SIMBOLOS_PARAMETROS[name]
    handles = [Line2D([0], [0], marker='o', linestyle='', color=CASE_COLORS[i],
        label=f'{case_name} — {parameter_symbol} = {parameter:g}', markersize=6)
    for i, (case_name, parameter, *_rest) in enumerate(results)]
    handles.append(Line2D([0], [0], marker='^', linestyle='', color='gray',
                          markeredgecolor='black', label='Último cruzamento', markersize=7))
    fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=10,bbox_to_anchor=(0.5, 0.02))
    if EXIBIR_TITULOS_GERAIS:
        fig.suptitle(f'{name} — seções de Poincaré', fontsize=14)
    bottom = 0.16 if (nrows == 1 and ncols == 1) else 0.075
    fig.tight_layout(rect=[0, bottom, 1, 0.96 if EXIBIR_TITULOS_GERAIS else 1])


# ==========================================================
# DIAGNÓSTICOS ADICIONAIS DE ESTABILIDADE
# ==========================================================

def lorenz_equilibria(rho):
    """Pontos de equilíbrio E+ e E- (válidos para rho > 1)."""
    if rho <= 1:
        return np.zeros((1, 3))
    a = np.sqrt(LORENZ_BETA * (rho - 1.0))
    return np.array([[a, a, rho-1.0], [-a, -a, rho-1.0]])


TOLERANCIAS_EQUILIBRIO = (1e-2, 1e-4, 1e-6)


def tempo_estabilizacao(time, distances, tolerancia):
    """Primeiro tempo a partir do qual d(t) < tolerância até o fim da simulação.

    Retorna None se não ocorrer no intervalo simulado. Não usa o limite
    artificial de exibição do gráfico logarítmico.
    """
    time = np.asarray(time, dtype=float)
    distances = np.asarray(distances, dtype=float)
    if not len(time) or len(time) != len(distances):
        return None
    # O máximo acumulado de trás para frente evita considerar um
    # cruzamento temporário da tolerância como estabilização.
    remaining_max = np.maximum.accumulate(distances[::-1])[::-1]
    valid = np.isfinite(remaining_max) & (remaining_max < tolerancia)
    indices = np.flatnonzero(valid)
    return float(time[indices[0]]) if len(indices) else None


def plotar_tabela_tempo(name, colunas, linhas, titulo, nota):
    """Tabela sem grade vertical, com linhas alternadas e nota alinhada ao corpo.

    O título e a fonte são inseridos posteriormente no documento do TCC.
    O argumento 'titulo' é mantido para compatibilidade com as chamadas.
    """
    fig, ax = plt.subplots(figsize=(10.8, 2.15 + 0.36 * len(linhas)))
    ax.axis('off')

    # Posição em coordenadas do próprio eixo (vale também para a nota).
    esquerda, base, largura, altura = 0.035, 0.29, 0.93, 0.60
    tabela = ax.table(
        cellText=linhas, colLabels=colunas,
        cellLoc='center', colLoc='center', loc='center',
        bbox=[esquerda, base, largura, altura]
    )
    tabela.auto_set_font_size(False)
    tabela.set_fontsize(10)

    for (r, c), cell in tabela.get_celld().items():
        # Não usar visible_edges='': isso oculta também o fundo da célula
        # em versões do Matplotlib. Manter as faces e zerar a espessura.
        cell.visible_edges = 'closed'
        cell.set_linewidth(0)
        cell.set_edgecolor('none')
        cell.set_facecolor('#D0D0D0' if r > 0 and r % 2 == 1 else 'white')
        if r == 0:
            cell.get_text().set_weight('bold')

    # Três traços principais, posicionados independentemente das células.
    total_linhas = len(linhas) + 1
    topo = base + altura
    divisao = topo - altura / total_linhas
    for y in (topo, divisao, base):
        ax.plot([esquerda, esquerda + largura], [y, y],
                color='#333333', linewidth=0.9,
                transform=ax.transAxes, clip_on=False, zorder=10)

    # Ajusta a quebra de linha à largura REAL da tabela, não a um
    # número fixo de caracteres. Mantém a nota alinhada à esquerda.
    tamanho_nota = 8.5
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    largura_disponivel_px = ax.get_window_extent(renderer).width * largura * 0.97
    palavras = ('Nota: ' + nota).split()
    linhas_nota = []
    linha_atual = ''
    for palavra in palavras:
        tentativa = f'{linha_atual} {palavra}'.strip()
        largura_texto_px, _, _ = renderer.get_text_width_height_descent(
            tentativa, plt.matplotlib.font_manager.FontProperties(size=tamanho_nota),
            ismath=False)
        if linha_atual and largura_texto_px > largura_disponivel_px:
            linhas_nota.append(linha_atual)
            linha_atual = palavra
        else:
            linha_atual = tentativa
    if linha_atual:
        linhas_nota.append(linha_atual)

    ax.text(esquerda, 0.17, '\n'.join(linhas_nota),
            ha='left', va='top', fontsize=tamanho_nota, color='#333333',
            transform=ax.transAxes)
    return fig


def texto_tempo(t):
    return f'{t:.2f}'.replace('.', ',') if t is not None else 'Não atingida'


def tabela_estabilizacao_lorenz(results):
    """Tabela em figura: distância ao equilíbrio de destino em toda a integração."""
    linhas = []
    for case_name, rho, time, trajectory, lambdas in results:
        if rho >= 24.74:  # neste conjunto, rho=28 é tratado como caso caótico
            linhas.append([f'{rho:g}', 'Não aplicável', 'Não aplicável', 'Não aplicável'])
            continue
        eq = lorenz_equilibria(rho)
        eq_destino = eq[np.argmin(np.linalg.norm(eq - trajectory[-1], axis=1))]
        dist = np.linalg.norm(trajectory - eq_destino, axis=1)
        tempos = [tempo_estabilizacao(time, dist, tol) for tol in TOLERANCIAS_EQUILIBRIO]
        linhas.append([f'{rho:g}'] + [texto_tempo(t) for t in tempos])
        print(f'  [Lorenz rho={rho:g}] tempos de estabilização: {tempos}')
    return plotar_tabela_tempo(
        'Lorenz', [r'$\rho$', r'$10^{-2}$', r'$10^{-4}$', r'$10^{-6}$'], linhas,
        'Lorenz — tempos de estabilização para diferentes tolerâncias',
        'Distância ao equilíbrio de destino; primeiro instante abaixo da tolerância até o tempo T. '
        'Não atingida = critério não cumprido; não aplicável = caso caótico.'
    )


def tempo_convergencia_retornos(t_cross, distancias, tolerancia, min_pares=10):
    """Primeiro instante com TODOS os retornos posteriores abaixo da tolerância.

    É exigido um mínimo de pares restantes para impedir um falso tempo obtido
    somente dos últimos 1-2 retornos. Isso é critério numérico finito, não prova.
    """
    if len(distancias) < min_pares:
        return None
    remain_max = np.maximum.accumulate(distancias[::-1])[::-1]
    candidatos = np.flatnonzero(np.isfinite(remain_max) & (remain_max < tolerancia))
    for i in candidatos:
        if len(distancias) - i >= min_pares:
            return float(t_cross[i])
    return None


def tabela_convergencia_periodica(name, results):
    """Tabela de estabilidade dos ciclos candidatos em seção y=0 crescente."""
    linhas = []
    simbolo = 'c' if name == 'Rössler' else r'$\beta$'
    for _caso, parametro, time, trajectory, lambdas in results:
        k = candidate_period(name, parametro)
        if k is None:
            linhas.append([f'{parametro:g}', '—', 'Não aplicável', 'Não aplicável', 'Não aplicável'])
            continue
        pts, tempos = crossing_points_window(trajectory, axis_index=1, level=0.0,
                                            start_index=0, return_times=True)
        if len(pts) <= k:
            linhas.append([f'{parametro:g}', f'{k}', 'Não atingida', 'Não atingida', 'Não atingida'])
            continue
        # Coordenadas da seção y=0: x e z. Mesma direção para todos.
        distancias = np.linalg.norm(pts[k:, [0, 2]] - pts[:-k, [0, 2]], axis=1)
        tempos_pares = tempos[k:]
        tempos_conv = [tempo_convergencia_retornos(tempos_pares, distancias, tol)
                       for tol in TOLERANCIAS_EQUILIBRIO]
        linhas.append([f'{parametro:g}', str(k)] + [texto_tempo(t) for t in tempos_conv])
        print(f'  [{name} parâmetro={parametro:g}] k={k}; tempos de retorno: {tempos_conv}')
    return plotar_tabela_tempo(
        name, [simbolo, 'k', r'$10^{-2}$', r'$10^{-4}$', r'$10^{-6}$'], linhas,
        f'{name} — tempos de convergência para órbitas periódicas candidatas',
        'Seção y = 0 crescente; distância entre retornos separados por k cruzamentos. '
        'Exigidos ao menos 10 pares posteriores. Não atingida = tolerância não satisfeita; '
        'não aplicável = sem período candidato.'
    )


def plot_lorenz_convergence(results):
    """Calcula a distância na trajetória completa e limita apenas a visualização."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)
    tcut = T_TRANSIENT
    for idx, (ax, (case_name, rho, time, trajectory, lambdas)) in enumerate(zip(axes.flat, results)):
        eq = lorenz_equilibria(rho)
        # Distância ao conjunto dos equilíbrios: evita escolher o ramo errado.
        distances = np.linalg.norm(trajectory[:, None, :] - eq[None, :, :], axis=2)
        dist = np.min(distances, axis=1)
        # Clip só para escala logarítmica; não interpretar valores abaixo disso.
        a, b = intervalo_visualizacao('Lorenz', 'equilibrio', idx)
        t_vis, d_vis = amostra_janela(time, dist, (a, b))
        ax.semilogy(t_vis, np.maximum(d_vis, 1e-13), linewidth=1.0)
        if a <= tcut <= b:
            ax.axvline(tcut, color='gray', linestyle='--', linewidth=1,
                       label='Fim do transiente')
        ax.set_xlim(a, b)
        ax.set_title(rf'{case_name} — $\rho={rho:g}$')
        ax.set_xlabel('Tempo')
        ax.set_ylabel('Distância ao equilíbrio mais próximo')
        ax.grid(True, alpha=0.20)
        # Indicador numérico no segmento pós-transiente.
        tail = dist[time >= tcut]
        print(f'  [Lorenz rho={rho:g}] distância mediana após transiente: '
              f'{np.median(tail):.3e}; distância final: {dist[-1]:.3e}')
    if EXIBIR_TITULOS_GERAIS:
        fig.suptitle('Lorenz — convergência para os pontos de equilíbrio')
    fig.tight_layout()


def rossler_return_points(trajectory, transient_steps):
    """Seção y=0, cruzamento crescente (dy/dt>0), com interpolação linear."""
    return crossing_points(trajectory, axis_index=1, level=0.0,
                           transient_steps=transient_steps, both_directions=False)


def cycle_repeat_error(values, period):
    """Erro relativo RMS entre pontos separados por k cruzamentos (não é prova)."""
    if len(values) < max(12, 3*period):
        return np.nan
    differences = values[period:] - values[:-period]
    scale = np.sqrt(np.mean(np.sum((values - np.mean(values, axis=0))**2, axis=1)))
    # Se a sequência está quase parada, escala absoluta passa a ser relevante.
    return np.sqrt(np.mean(np.sum(differences**2, axis=1))) / max(scale, 1e-9)


def candidate_period(name, parameter):
    for p, k in PERIODIC_RETURN_K.get(name, {}).items():
        if np.isclose(parameter, p):
            return k
    return None


def plot_periodic_convergence(name, results):
    """Convergência dos retornos de Poincaré para órbitas periódicas candidatas."""
    simbolo = SIMBOLOS_PARAMETROS[name]
    selected = []
    for item in results:
        k = candidate_period(name, item[1])
        if k is not None:
            selected.append((item, k))
    if not selected:
        return

    fig, axes = plt.subplots(len(selected), 1, figsize=(12, 3.6 * len(selected)), sharex=False)
    if len(selected) == 1:
        axes = [axes]

    for ax, ((case_name, parameter, time, trajectory, lambdas), k) in zip(axes, selected):
        pts, t_cross = crossing_points_window(trajectory, axis_index=1, level=0.0, start_index=0,
                                              end_index=None, both_directions=False, return_times=True)
        idx = next(i for i, r in enumerate(results) if np.isclose(r[1], parameter))
        color = CASE_COLORS[idx]
        a, b = intervalo_visualizacao(name, 'periodicidade', idx)
        planar = pts[:, [0, 2]] if len(pts) else np.empty((0, 2))
        if len(planar) > k:
            distances = np.linalg.norm(planar[k:] - planar[:-k], axis=1)
            t_plot = t_cross[k:]
            vis = (t_cross[:-k] >= a) & (t_plot <= b)
            ax.semilogy(t_plot[vis], np.maximum(distances[vis], 1e-15), color=color, linewidth=1.1, alpha=CASE_ALPHA)
            ax.axvline(T_TRANSIENT, color='gray', linestyle='--', linewidth=1.0)
            ax.set_title(
                f'{case_name} — {simbolo} = {parameter:g} — retorno candidato k = {k}',
                fontsize=11,
                pad=9
            )
            ax.set_ylabel(r'$\|P_{n+k}-P_n\|$', fontsize=11)
            ax.grid(True, alpha=0.20)
            tail = distances[t_plot >= T_TRANSIENT]
            if len(tail):
                print(f'  [{name} parâmetro={parameter:g}] mediana pós-transiente de ||P_(n+{k})-P_n|| = {np.median(tail):.3e}; final = {tail[-1]:.3e}')
        else:
            ax.text(0.5, 0.5, 'Cruzamentos insuficientes', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(
                f'{case_name} — {simbolo} = {parameter:g} — retorno candidato k = {k}',
                fontsize=11,
                pad=9
            )
            ax.grid(True, alpha=0.20)
        ax.set_xlim(a, b)
        ax.set_xlabel('Tempo do cruzamento', fontsize=11)
        ax.tick_params(axis='both', labelsize=10)
    if EXIBIR_TITULOS_GERAIS:
        if name == 'Chua':
            fig.suptitle(
                'Chua — diagnóstico de recorrência (mapa de Poincaré)'
            )
        else:
            fig.suptitle(
                f'{name} — convergência para órbitas periódicas candidatas '
                '(mapa de Poincaré)'
            ) 
    fig.tight_layout(
        h_pad=2.2,
        rect=[0, 0, 1, 0.97 if EXIBIR_TITULOS_GERAIS else 1]
    )


def set_zoom_limits(ax, values, margin_fraction=0.18, minimum_span=1e-5):
    """Amplia um eixo a partir dos dados, evitando limites idênticos."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return
    low, high = float(np.min(values)), float(np.max(values))
    center = (low + high) / 2.0
    span = max(high - low, minimum_span)
    padding = max(margin_fraction * span, 0.5 * (span - (high - low)))
    ax.set_ylim(center - (high - low)/2 - padding,
                center + (high - low)/2 + padding)


def plot_rossler_return_maps(results):
    """Seção y=0 crescente e série de x_n; escala ampla para c=2, sem destaques especiais."""
    fig, axes = plt.subplots(4, 2, figsize=(13, 13))
    cut = int(T_TRANSIENT / DT)
    for row, (case_name, c, time, trajectory, lambdas) in enumerate(results):
        pts_all, times = crossing_points(trajectory, 1, 0.0, cut, return_times=True)
        a, b = intervalo_visualizacao('Rössler', 'periodicidade', row)
        vis = (times >= a) & (times <= b)
        pts = pts_all[vis]
        if len(pts_all):
            tail = pts_all[-min(80, len(pts_all)):][:, [0, 2]]
            errors = {k: cycle_repeat_error(tail, k) for k in (1, 2, 4, 8)}
            print(f'  [Rössler c={c:g}] seção y=0 crescente: {len(pts_all)} cruzamentos; '
                  + '; '.join(f'erro k={k}: {v:.3g}' for k, v in errors.items()))
        left, right = axes[row]
        color = CASE_COLORS[row]
        if len(pts) == 0:
            for ax in (left, right):
                ax.text(.5, .5, 'Sem cruzamentos', ha='center', va='center',
                        transform=ax.transAxes)
        else:
            left.scatter(pts[:, 0], pts[:, 2], s=19, alpha=.75, color=color)
            right.plot(np.flatnonzero(vis), pts[:, 0], marker='.',
                       markersize=3, linewidth=.6, color=color, alpha=CASE_ALPHA)
            if np.isclose(c, 2.0):
                # Escala deliberadamente ampla para evidenciar a concentração
                # dos cruzamentos SEM arredondar, substituir ou ocultar pontos.
                # Os limites abrangem todos os retornos e garantem uma janela
                # mínima de 2 unidades em x, 1 unidade em z e 2 em x_n.
                x_centro = float(np.median(pts[:, 0]))
                z_centro = float(np.median(pts[:, 2]))
                raio_x = max(1.0, 0.6 * float(np.ptp(pts[:, 0])))
                raio_z = max(0.5, 0.6 * float(np.ptp(pts[:, 2])))
                left.set_xlim(x_centro - raio_x, x_centro + raio_x)
                left.set_ylim(z_centro - raio_z, z_centro + raio_z)
                right.set_ylim(x_centro - raio_x, x_centro + raio_x)
        # Títulos dos painéis
        left.set_title(
            f'c={c:g} — seção y=0 crescente '
            f'({len(pts)} pontos; t={a:g}–{b:g})',
            fontsize=11,
            pad=9
        )
        right.set_title(
            'Sequência de retornos',
            fontsize=11,
            pad=9
        )

        # Rótulos dos eixos
        left.set_xlabel('x no cruzamento', fontsize=11)
        left.set_ylabel('z no cruzamento', fontsize=11)

        right.set_xlabel('Número do cruzamento n', fontsize=11)
        right.set_ylabel(r'$x_n$', fontsize=11)

        # Valores das escalas
        for ax in (left, right):
            ax.tick_params(axis='both', labelsize=10)
            ax.grid(True, alpha=0.20)

    
    if EXIBIR_TITULOS_GERAIS:
        fig.suptitle(
            'Rössler — seção transversal e retornos após transiente',
            fontsize=14
        )

    fig.tight_layout(
        h_pad=2.2,
        w_pad=2.0,
        rect=[0, 0, 1, 0.97 if EXIBIR_TITULOS_GERAIS else 1]
    )


def plot_chua_periodicity(results):
    """Diagnóstico de retornos de Chua em y=0 crescente para beta 29.4 e 32.8.

    O gráfico de distâncias mede repetição sucessiva, não prova período 1.
    Para órbitas de período k>1, comparar retornos separados por k cruzamentos.
    """
    choices = [item for item in results if any(np.isclose(item[1], b) for b in (29.4, 32.8))]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cut = int(T_TRANSIENT / DT)
    for row, (_, beta, _, trajectory, _) in enumerate(choices):
        pts, times = crossing_points(trajectory, axis_index=1, level=0.0, transient_steps=cut, return_times=True)
        ax_scatter, ax_delta = axes[row]
        idx = next(i for i, result in enumerate(results) if np.isclose(result[1], beta))
        color = CASE_COLORS[idx]
        a, b = intervalo_visualizacao('Chua', 'periodicidade', idx)
        vis = (times >= a) & (times <= b)
        if np.any(vis):
            ax_scatter.scatter(pts[vis, 0], pts[vis, 2], s=16, alpha=.8, color=color)
        else:
            ax_scatter.text(.5, .5, 'Sem cruzamentos', ha='center', va='center',
                            transform=ax_scatter.transAxes)
        ax_scatter.set_title(
            rf'$\beta={beta:g}$ — seção $y=0$ crescente '
            rf'({np.count_nonzero(vis)} cruzamentos; t={a:g}–{b:g})',
            fontsize=11,
            pad=9
        )
        ax_scatter.set_xlabel('x no cruzamento', fontsize=11)
        ax_scatter.set_ylabel('z no cruzamento', fontsize=11)
        if len(pts) >= 2:
            planar = pts[:, [0, 2]]
            delta = np.linalg.norm(np.diff(planar, axis=0), axis=1)
            pair_vis = vis[:-1] & vis[1:]
            ax_delta.semilogy(np.arange(1, len(pts))[pair_vis], np.maximum(delta[pair_vis], 1e-15),
                              color=color, linewidth=1.0, alpha=CASE_ALPHA)
            errors = {k: cycle_repeat_error(planar[-min(80,len(planar)):], k)
                      for k in (1, 2, 4, 8)}
            print(f'  [Chua beta={beta:g}] seção y=0 crescente: {len(pts)} cruzamentos; '
                  + '; '.join(f'erro k={k}: {v:.3g}' for k, v in errors.items()))
        else:
            ax_delta.text(.5, .5, 'Cruzamentos insuficientes', ha='center', va='center',
                          transform=ax_delta.transAxes)  
        ax_delta.set_title(
            rf'$\beta={beta:g}$ — distância entre cruzamentos sucessivos',
            fontsize=11,
            pad=9
        )
        ax_delta.set_xlabel('Número do par n', fontsize=11)
        ax_delta.set_ylabel(r'$\Delta_n=\|P_{n+1}-P_n\|$', fontsize=11)

        for ax in (ax_scatter, ax_delta):
            ax.tick_params(axis='both', labelsize=10)
            ax.grid(True, alpha=0.20)

    if EXIBIR_TITULOS_GERAIS:
        fig.suptitle('Chua — investigação de periodicidade (seção y=0 crescente)')
    fig.tight_layout(h_pad=2.2, w_pad=2.0)


# ==========================================================
# GRÁFICOS DAS VARIÁVEIS E ESPAÇOS DE FASE
# ==========================================================

def plot_variables_combined(name, results, parameter_symbol):
    parameter_symbol = SIMBOLOS_PARAMETROS[name]
    """Três figuras: uma para cada variável, com os quatro casos sobrepostos."""
    for variable_index, variable_name in enumerate(('x', 'y', 'z')):
        fig, ax = plt.subplots(figsize=(13, 5.5))
        for case_index, (case_name, parameter, time, trajectory, lambdas) in enumerate(results):
            ax.plot(time, trajectory[:, variable_index],
                    linewidth=CASE_LINEWIDTHS[case_index],
                    linestyle=CASE_LINESTYLES[case_index],
                    alpha=CASE_ALPHA,
                    color=CASE_COLORS[case_index],
                    label=f'{case_name} ({parameter_symbol}={parameter:g})')
        ax.set_xlim(*intervalo_visualizacao(name, 'geral'))
        ax.set_xlabel('Tempo')
        ax.set_ylabel(f'{variable_name}(t)')
        if EXIBIR_TITULOS_GERAIS:
            ax.set_title(f'{name} — comparação geral de {variable_name}(t)')
        ax.grid(True, alpha=0.20)
        ax.legend(loc='best', fontsize=9)
        fig.tight_layout()


def plot_variables_separated(name, results, parameter_symbol):
    parameter_symbol = SIMBOLOS_PARAMETROS[name]
    """Três figuras: uma por variável, cada uma com 4 painéis verticais (4 x 1)."""
    for variable_index, variable_name in enumerate(('x', 'y', 'z')):
        fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=False)
        for case_index, (ax, (case_name, parameter, time, trajectory, lambdas)) in enumerate(zip(axes, results)):
            ax.plot(time, trajectory[:, variable_index],
                    linewidth=CASE_LINEWIDTHS[case_index],
                    linestyle=CASE_LINESTYLES[case_index],
                    alpha=CASE_ALPHA,
                    color=CASE_COLORS[case_index])
            ax.set_xlim(*intervalo_visualizacao(name, 'individuais', case_index))
            ax.set_title(f'{case_name} ({parameter_symbol} = {parameter:g})', fontsize=10)
            ax.set_ylabel(f'{variable_name}(t)')
            ax.grid(True, alpha=0.20)
        for ax in axes:
            ax.set_xlabel('Tempo')
        if EXIBIR_TITULOS_GERAIS:
            fig.suptitle(f'{name} — variável {variable_name}(t): comparação individual dos quatro casos', y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97 if EXIBIR_TITULOS_GERAIS else 1])


def formatar_eixos_3d(ax):
    """Mostra apenas as casas decimais necessárias às marcações do eixo.

    A formatação usa as posições dos ticks após definição do localizador;
    o formatter não emprega offset automático.
    """
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))

        def formatter(value, position, current_axis=axis):
            ticks = np.asarray(current_axis.get_majorticklocs())
            ticks = np.sort(ticks[np.isfinite(ticks)])
            diffs = np.diff(ticks)
            diffs = diffs[diffs > 1e-12]
            if len(diffs) == 0:
                decimals = 2
            else:
                step = float(np.min(diffs))
                decimals = 0
                while decimals < 5 and not np.isclose(step*10**decimals,
                                                         round(step*10**decimals),
                                                         atol=1e-7, rtol=1e-7):
                    decimals += 1
            label = f'{value:.{decimals}f}'
            if abs(value) < 0.5 * 10**(-decimals):
                label = f'{0:.{decimals}f}'
            return label

        axis.set_major_formatter(FuncFormatter(formatter))


def plot_phase_space(name, results):
    simbolo = SIMBOLOS_PARAMETROS[name]
    fig = plt.figure(figsize=(14, 11))
    transient_steps = int(T_TRANSIENT / DT)
    for index, (case_name, parameter, time, trajectory, lambdas) in enumerate(results, start=1):
        ax = fig.add_subplot(2, 2, index, projection='3d')
        # Nos três casos não caóticos do Lorenz, a trajetória após o
        # transiente praticamente coincide com o ponto de equilíbrio.
        # Mostrar a trajetória completa permite enxergar a convergência.
        # Para o quarto caso e os demais sistemas, manter apenas a parte
        # pós-transiente evidencia o comportamento assintótico.
        show_full = name == 'Lorenz' and index <= 3
        janela_fase = intervalo_visualizacao(name, 'fase', index - 1)
        _, traj = amostra_janela(time, trajectory, janela_fase)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], linewidth=0.8,
                color=CASE_COLORS[index - 1], alpha=CASE_ALPHA)
        if show_full:
            # Identifica o equilíbrio ao qual a trajetória se aproxima.
            eq = lorenz_equilibria(parameter)
            final_eq = eq[np.argmin(np.linalg.norm(eq - trajectory[-1], axis=1))]
            ax.scatter(*final_eq, color=CASE_COLORS[index - 1], s=36,
                       marker='o', edgecolors='white', linewidths=0.7,
                       depthshade=False)
            ax.set_title(f'{case_name} — {simbolo} = {parameter:g} (t={janela_fase[0]:g}–{janela_fase[1]:g})')
        else:
            ax.set_title(f'{case_name} — {simbolo} = {parameter:g} (t={janela_fase[0]:g}–{janela_fase[1]:g})')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        # Evita a notação de offset (por exemplo, 1e-12 + 4.899) nos
        # eixos 3D. Nos casos estáveis, a trajetória converge para um
        # equilíbrio e as variações restantes são apenas muito pequenas.
        formatar_eixos_3d(ax)
    if EXIBIR_TITULOS_GERAIS:
        fig.suptitle(f'{name} — espaços de fase', fontsize=16)
    plt.tight_layout()


def plot_lyapunov_summary(name, results, parameter_symbol):
    parameter_symbol = SIMBOLOS_PARAMETROS[name]
    labels = [f'{case_name}\n{parameter_symbol}={parameter:g}' for case_name, parameter, *_ in results]
    values = np.array([lambdas for *_, lambdas in results])
    plt.figure(figsize=(11, 6))
    plt.plot(labels, values[:, 0], marker='o', linewidth=1.8, color='tab:blue', label=r'$\lambda_1$')
    plt.plot(labels, values[:, 1], marker='s', linewidth=1.8, color='tab:orange', label=r'$\lambda_2$')
    plt.plot(labels, values[:, 2], marker='^', linewidth=1.8, color='tab:green', label=r'$\lambda_3$')
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.ylabel('Expoente de Lyapunov')
    if EXIBIR_TITULOS_GERAIS:
        plt.title(f'Espectro de Lyapunov — {name}')
    plt.grid(True, axis='y', alpha=0.3)
    plt.legend()
    plt.tight_layout()


def salvar_figuras_sistema(name, numeros):
    """Exporta as figuras deste sistema antes de exibi-las."""
    nomes = [f'variavel_{v}_comparacao' for v in ('x', 'y', 'z')]
    nomes += [f'variavel_{v}_individuais' for v in ('x', 'y', 'z')]
    nomes += ['espacos_de_fase', 'expoentes_de_lyapunov', 'secoes_de_poincare']
    if name == 'Lorenz':
        nomes += ['convergencia_equilibrio', 'tabela_estabilizacao']
    else:
        nomes += ['mapa_de_retorno' if name == 'Rössler' else 'investigacao_periodicidade',
                  'convergencia_periodicidade', 'tabela_convergencia']
    if len(numeros) != len(nomes):
        raise RuntimeError(f'Quantidade inesperada de figuras em {name}: {len(numeros)}')
    formato = FORMATO_FIGURAS.lower().lstrip('.')
    pasta = Path(PASTA_FIGURAS)
    if not pasta.is_absolute():
        pasta = Path(__file__).resolve().parent / pasta
    pasta = pasta / ('Rossler' if name == 'Rössler' else name)
    pasta.mkdir(parents=True, exist_ok=True)
    for numero, nome in zip(numeros, nomes):
        arquivo = pasta / f'{nome}.{formato}'
        plt.figure(numero).savefig(arquivo, format=formato, dpi=DPI_FIGURAS,
                                   bbox_inches='tight', facecolor='white')
        print(f'  Figura salva: {arquivo}')


def run_system(name, system_function, jacobian_function, initial_state, cases, parameter_symbol):
    global T_TOTAL, T_TRANSIENT
    T_TOTAL = TEMPOS[name]['total']
    T_TRANSIENT = TEMPOS[name]['transiente']
    print(f'\nConfiguração de {name}: T={T_TOTAL:g}, transiente={T_TRANSIENT:g}, DT={DT:g}, janela geral={intervalo_visualizacao(name, "geral")}')
    results = []
    print('\n' + '=' * 72 + f'\n{name.upper()}\n' + '=' * 72)
    for case_name, parameter in cases:
        print(f'Simulando {case_name}: {parameter_symbol} = {parameter:g}')
        time, trajectory = simulate(system_function, initial_state, parameter)
        lambdas = lyapunov_spectrum(system_function, jacobian_function, initial_state, parameter)
        results.append((case_name, parameter, time, trajectory, lambdas))
        print('  ' + ', '.join(f'lambda_{i+1} = {value:.6f}' for i, value in enumerate(lambdas)))
    figuras_anteriores = set(plt.get_fignums())
    # Para todos os sistemas: três comparações gerais e três figuras 4 x 1.
    plot_variables_combined(name, results, parameter_symbol)
    plot_variables_separated(name, results, parameter_symbol)

    plot_phase_space(name, results)
    plot_lyapunov_summary(name, results, parameter_symbol)
    plot_poincare(name, results)
    if name == 'Lorenz':
        plot_lorenz_convergence(results)
        tabela_estabilizacao_lorenz(results)
    elif name == 'Rössler':
        plot_rossler_return_maps(results)
        plot_periodic_convergence(name, results)
        tabela_convergencia_periodica(name, results)
    elif name == 'Chua':
        plot_chua_periodicity(results)
        plot_periodic_convergence(name, results)
        tabela_convergencia_periodica(name, results)

    # Mostra somente as figuras deste sistema. O programa só continua
    # quando o usuário fecha as janelas abertas.
    novas_figuras = sorted(set(plt.get_fignums()) - figuras_anteriores)
    if SALVAR_FIGURAS:
        salvar_figuras_sistema(name, novas_figuras)
    if EXIBIR_FIGURAS:
        plt.show(block=True)
    for numero in novas_figuras:
        plt.close(numero)
    return results


def print_final_summary(all_results):
    print('\n' + '=' * 104 + '\nRESUMO FINAL — ESPECTRO DE LYAPUNOV\n' + '=' * 104)
    print(f"{'Sistema':<10}{'Caso':<24}{'Parâmetro':>12}{'lambda_1':>14}{'lambda_2':>14}{'lambda_3':>14}")
    print('-' * 104)
    for system_name, results in all_results:
        for case_name, parameter, time, trajectory, lambdas in results:
            print(f'{system_name:<10}{case_name:<24}{parameter:>12.4f}{lambdas[0]:>14.6f}{lambdas[1]:>14.6f}{lambdas[2]:>14.6f}')


if __name__ == '__main__':
    if EXIBIR_FIGURAS:
        print('Os gráficos serão apresentados por sistema. Feche as janelas abertas')
        print('para continuar para o próximo conjunto de gráficos.\n')

    configuracoes = [
        ('Lorenz', lorenz, jacobian_lorenz, LORENZ_INITIAL, LORENZ_CASES, 'rho'),
        ('Rössler', rossler, jacobian_rossler, ROSS_INITIAL, ROSS_CASES, 'c'),
        ('Chua', chua, jacobian_chua, CHUA_INITIAL, CHUA_CASES, 'beta'),
    ]
    all_results = []
    for config in configuracoes:
        nome = config[0]
        if not SISTEMAS_ATIVOS[nome]:
            print(f'{nome}: simulação desativada.')
            continue
        resultados = run_system(*config)
        all_results.append((nome, resultados))

    if all_results:
        print_final_summary(all_results)
    else:
        print('Nenhum sistema foi selecionado.')
