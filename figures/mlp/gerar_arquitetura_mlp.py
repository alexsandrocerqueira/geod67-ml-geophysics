"""Gera o esquema da MLP utilizada na terceira aula prática.

Execute com: python figures/mlp/gerar_arquitetura_mlp.py
"""

from pathlib import Path
import math

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch


def conectar(ax, inicio, fim, raio_inicio=0, raio_fim=0.53,
             cor='#7b848d', espessura=0.9, alpha=0.66, tracejado=False):
    """Desenha uma conexão até a borda do neurônio de destino."""
    dx, dy = fim[0] - inicio[0], fim[1] - inicio[1]
    distancia = math.hypot(dx, dy)
    direcao = (dx / distancia, dy / distancia)
    origem = (inicio[0] + raio_inicio * direcao[0],
              inicio[1] + raio_inicio * direcao[1])
    destino = (fim[0] - raio_fim * direcao[0],
               fim[1] - raio_fim * direcao[1])

    seta = FancyArrowPatch(
        origem, destino, arrowstyle='-|>', mutation_scale=12,
        linewidth=espessura, color=cor, alpha=alpha,
        linestyle=(0, (4, 3)) if tracejado else '-', zorder=1
    )
    ax.add_patch(seta)


def gerar_figura():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 13,
        'svg.fonttype': 'none',
        'savefig.facecolor': 'white'
    })

    fig, ax = plt.subplots(figsize=(16, 9))
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.075, top=0.89)
    ax.set_xlim(0, 19)
    ax.set_ylim(-0.55, 10.35)
    ax.set_aspect('equal')
    ax.axis('off')

    atributos = ['Facies', 'GR', 'ILD_log10', 'DeltaPHI', 'PHIND',
                 'NM_M', 'RELPOS', 'PHID', 'PHIN', 'Formation_num']
    entradas = [(4.6, float(y)) for y in np.linspace(8.6, 0.6, 10)]
    oculta_1 = [(8.8, 7.6), (8.8, 4.6), (8.8, 1.6)]
    oculta_2 = [(12.4, 6.25), (12.4, 2.95)]
    saida = [(16.0, 4.6)]
    raio = 0.53

    for inicio in entradas:
        for fim in oculta_1:
            conectar(ax, inicio, fim, raio_inicio=0.17)
    for inicio in oculta_1:
        for fim in oculta_2:
            conectar(ax, inicio, fim, raio_inicio=raio,
                     cor='#46515c', espessura=1.6, alpha=0.84)
    for inicio in oculta_2:
        conectar(ax, inicio, saida[0], raio_inicio=raio,
                 cor='#26323d', espessura=2.0, alpha=0.95)

    for i, ((x, y), nome) in enumerate(zip(entradas, atributos), start=1):
        ax.add_patch(Rectangle(
            (x - 0.16, y - 0.16), 0.32, 0.32,
            facecolor='#eef1f4', edgecolor='#26323d',
            linewidth=1.5, zorder=4
        ))
        ax.text(x - 0.42, y, f'$x_{{{i}}}$   {nome}',
                ha='right', va='center', fontsize=13, color='#202a33')

    for camada in [oculta_1, oculta_2, saida]:
        for i, (x, y) in enumerate(camada, start=1):
            ax.add_patch(Circle(
                (x, y), raio, facecolor='#e4e9ee', edgecolor='#26323d',
                linewidth=2.0, zorder=4
            ))
            ax.text(x, y, str(i), ha='center', va='center',
                    fontsize=23, fontweight='bold', color='#111820', zorder=5)

    # A referência utiliza entradas constantes -1 para os limiares.
    for vies, destinos in [((7.1, 9.15), oculta_1),
                           ((10.75, 8.75), oculta_2),
                           ((14.55, 7.1), saida)]:
        for destino in destinos:
            conectar(ax, vies, destino, raio_inicio=0.14,
                     cor='#37414b', espessura=1.25, alpha=0.9, tracejado=True)
        ax.add_patch(Rectangle(
            (vies[0] - 0.13, vies[1] - 0.13), 0.26, 0.26,
            facecolor='#26323d', edgecolor='#26323d', zorder=4
        ))
        ax.text(vies[0], vies[1] + 0.28, r'$-1$',
                ha='center', va='bottom', fontsize=15, color='#202a33')

    conectar(ax, saida[0], (17.65, 4.6), raio_inicio=raio,
             raio_fim=0, cor='#26323d', espessura=2.2, alpha=1)
    ax.text(17.8, 4.6, r'$\widehat{PE}$',
            ha='left', va='center', fontsize=23, color='#202a33')
    ax.text(17.8, 4.05, 'PE estimado (b/e)', ha='left', va='center',
            fontsize=11.5, color='#54606b')

    for x, titulo, detalhe in [
        (4.6, 'Entrada', '10 atributos'),
        (8.8, 'Camada oculta 1', '3 neurônios · tanh'),
        (12.4, 'Camada oculta 2', '2 neurônios · tanh'),
        (16.0, 'Saída', '1 neurônio · linear')
    ]:
        ax.text(x, 10.15, titulo, ha='center', va='center',
                fontsize=14, fontweight='bold', color='#202a33')
        ax.text(x, 9.75, detalhe, ha='center', va='center',
                fontsize=12, color='#54606b')

    for x, texto in [
        (6.65, r'$\mathbf{W}^{(1)}:\ 10\times3$'),
        (10.6, r'$\mathbf{W}^{(2)}:\ 3\times2$'),
        (14.25, r'$\mathbf{W}^{(3)}:\ 2\times1$')
    ]:
        ax.text(x, -0.32, texto, ha='center', va='center',
                fontsize=12, color='#54606b')

    fig.suptitle('MLP para estimar o perfil fotoelétrico (PE)',
                 x=0.53, y=0.965, fontsize=21, fontweight='bold', color='#202a33')
    fig.text(0.53, 0.925,
             'Arquitetura 10 → 3 → 2 → 1  |  44 parâmetros treináveis',
             ha='center', va='center', fontsize=14, color='#54606b')
    fig.text(
        0.5, 0.035,
        'Entradas constantes −1 representam os vieses; no Keras, b = −θ. '
        'Os pesos das conexões são ajustados durante o treinamento.',
        ha='center', va='center', fontsize=11.5, color='#54606b'
    )

    pasta = Path(__file__).resolve().parent
    for extensao in ['png', 'svg']:
        destino = pasta / f'arquitetura_mlp.{extensao}'
        fig.savefig(destino, dpi=200, bbox_inches='tight', pad_inches=0.2)
        print(destino)

    plt.close(fig)


if __name__ == '__main__':
    gerar_figura()
