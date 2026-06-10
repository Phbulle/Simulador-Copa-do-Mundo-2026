# 🏆 Simulador da Copa do Mundo 2026 (100.000 Simulações)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Science-150458?style=for-the-badge&logo=pandas)
![SciPy](https://img.shields.io/badge/SciPy-Mathematics-8CAAE6?style=for-the-badge&logo=scipy)
![Status](https://img.shields.io/badge/Status-Concluído-success?style=for-the-badge)

A Copa do Mundo de 2026 será a maior da história, com 48 seleções e 104 jogos. O cérebro humano não consegue processar tantas variáveis para adivinhar o chaveamento perfeito. Por isso, este projeto substitui os "achismos" de boteco por **Ciência de Dados**. 

Construí um supercomputador virtual em Python que jogou a Copa do Mundo inteira **100.000 vezes** para descobrir as verdadeiras probabilidades matemáticas de quem será o campeão.

🎥 **[ASSISTA AO VÍDEO EXPLICATIVO NO YOUTUBE AQUI](COLOQUE_O_LINK_DO_SEU_VIDEO_AQUI)**

---

## 🧠 A Matemática por Trás do Código

O simulador não usa a força bruta de forma cega; ele é alimentado por três pilares matemáticos:

### 1. ELO Rating (A Força)
Para medir o "Overall" real de cada seleção, o código consome dados baseados no sistema **ELO Rating** (o mesmo do xadrez). É um sistema de soma zero: se uma seleção favorita ganha, ganha poucos pontos. Se uma zebra acontece, ocorre uma transferência massiva de pontos, ajustando a força das equipes de forma dinâmica a cada fase do torneio.

### 2. Distribuição de Poisson (O Placar)
Futebol não se ganha em porcentagem de probabilidade, ganha-se em gols. A biblioteca `SciPy` é utilizada para aplicar a **Distribuição de Poisson**. O algoritmo pega a expectativa de vitória de um time e fatias da média histórica de gols em Copas (2.69 gols/jogo), rodando um "dado virtual viciado" (`poisson.rvs`) para gerar placares exatos e realistas (ex: 2x0, 1x1).

### 3. Método de Monte Carlo (A Força Bruta)
Para eliminar o ruído da sorte e encontrar a tendência estatística pura, o algoritmo cria um loop que simula o torneio inteiro 100.000 vezes, testando todas as anomalias, zebras e cruzamentos possíveis.

---

## 🛠️ Tecnologias Utilizadas

* **Python:** Linguagem principal do motor de simulação.
* **Pandas & NumPy:** Manipulação dos dataframes massivos e dos históricos de confrontos.
* **SciPy:** Cálculos estatísticos e geração das variáveis aleatórias (Poisson).
* **Matplotlib & Seaborn:** Geração de gráficos para visualização das distribuições matemáticas.

---

## 🚀 Como Executar o Projeto na Sua Máquina

Você pode baixar este repositório e rodar o explorador de dados interativo no seu próprio terminal!

### Pré-requisitos
Certifique-se de ter o Python instalado. Clone o repositório e instale as bibliotecas necessárias:

```bash
git clone [https://github.com/SEU_USUARIO/scout-football-2026.git](https://github.com/SEU_USUARIO/scout-football-2026.git)
cd scout-football-2026
pip install pandas numpy scipy matplotlib seaborn
```

## O que você pode fazer no terminal:

* Ver a jornada campeã de uma zebra (ex: Cabo Verde, Egito).

* Analisar o retrospecto de confrontos diretos (ex: Brasil x França em 100k universos).

* Ver o Top 5 das finais que mais se repetiram.

* Listar os IDs exatos das simulações vencedoras.

* Ver o Ranking Geral com as porcentagens de títulos de cada país.

* Gerar e salvar gráficos em PNG mostrando a Distribuição de Poisson de confrontos específicos.
