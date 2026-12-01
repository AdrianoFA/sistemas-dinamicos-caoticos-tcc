# Análise Comparativa dos Sistemas Dinâmicos de Lorenz, Rössler e Chua

Este repositório reúne o código-fonte e as figuras produzidas no desenvolvimento de um Trabalho de Conclusão de Curso (TCC) dedicado à análise comparativa dos comportamentos dinâmicos dos sistemas de Lorenz, Rössler e Chua.

O estudo investiga diferentes configurações desses sistemas não lineares, considerando a evolução temporal das trajetórias, suas representações no espaço de fase, as seções de Poincaré, os expoentes de Lyapunov e os indicadores de convergência e recorrência.

## Objetivo

Investigar e comparar os comportamentos dinâmicos dos sistemas de Lorenz, Rössler e Chua por meio de simulações numéricas, identificando características associadas a regimes regulares, transições dinâmicas e caos determinístico.

## Sistemas estudados

Foram considerados quatro valores do parâmetro de controle para cada sistema.

| Sistema | Parâmetros fixos | Parâmetro de controle |
|---|---|---|
| Lorenz | σ = 10; β = 8/3 | ρ = 10, 15, 20, 28 |
| Rössler | a = b = 0,2 | c = 2,0; 3,7; 4,1; 5,7 |
| Chua | α = 15,6; m₀ = −8/7; m₁ = −5/7 | β = 28; 29,4; 30,2; 32,8 |

As condições iniciais foram mantidas constantes entre as configurações de cada sistema, permitindo avaliar o efeito da variação dos parâmetros de controle.

## Metodologia

As equações diferenciais foram resolvidas numericamente utilizando o método de Runge-Kutta de quarta ordem (RK4).

As análises realizadas incluem:

- Evolução temporal das variáveis de estado;
- Representação das trajetórias no espaço de fase;
- Construção de seções de Poincaré;
- Estimativa dos expoentes de Lyapunov;
- Investigação da convergência para pontos de equilíbrio;
- Análise das distâncias entre retornos às seções de Poincaré;
- Verificação da sensibilidade dos resultados ao passo de integração.

A interpretação dos resultados considera as limitações das simulações em tempo finito. Em particular, padrões recorrentes são tratados como evidências de órbitas periódicas candidatas quando os critérios numéricos não permitem confirmar definitivamente sua periodicidade.

## Ambiente computacional

O desenvolvimento e a execução das simulações foram realizados com:

- Python 3.14.3;
- NumPy 2.4.4;
- Matplotlib 3.10.8;
- Windows 10.

As versões indicadas correspondem ao ambiente utilizado no desenvolvimento do trabalho.

## Execução

Para executar os programas, é necessário possuir o Python e as bibliotecas utilizadas.

As bibliotecas principais podem ser instaladas com o comando:

```bash
python -m pip install numpy matplotlib
```

Após obter os arquivos do repositório, execute o programa principal pelo terminal:

```bash
python NOME_DO_PROGRAMA.py
```

Substitua `NOME_DO_PROGRAMA.py` pelo nome do arquivo Python disponibilizado no repositório.

As configurações dos parâmetros e das simulações podem ser consultadas no código-fonte. Dependendo das configurações utilizadas, a execução poderá produzir diferentes gráficos e resultados numéricos.

## Figuras e resultados

O repositório também disponibiliza as 23 figuras utilizadas na monografia.

As figuras apresentam os resultados visuais das análises numéricas, incluindo trajetórias no espaço de fase, evoluções temporais, seções de Poincaré, expoentes de Lyapunov e indicadores de convergência.

Os arquivos estão numerados de acordo com a ordem de apresentação na monografia, facilitando a identificação dos resultados correspondentes.

## Reprodutibilidade

O código-fonte e as figuras são disponibilizados com o objetivo de documentar os procedimentos computacionais utilizados no estudo e facilitar a reprodução das análises.

Pequenas diferenças numéricas podem ocorrer em função do ambiente de execução, das configurações escolhidas e da precisão dos cálculos.

## Autor

Adriano F. A.

Trabalho de Conclusão de Curso desenvolvido na Escola de Artes, Ciências e Humanidades da Universidade de São Paulo (EACH-USP).

## Repositório

https://github.com/AdrianoFA/sistemas-dinamicos-caoticos-tcc
