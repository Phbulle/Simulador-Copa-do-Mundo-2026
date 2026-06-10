import pandas as pd
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson
import seaborn as sns

plt.style.use('dark_background')
sns.set_context("talk")

# ==============================================================================
# 1. CARREGAR A BASE DE DADOS
# ==============================================================================
ARQUIVO_CSV = "5_historico_completo_todas_copas.csv"

print("⏳ Carregando o multiverso de Copas do Mundo... Isso pode levar alguns segundos.")
try:
    df = pd.read_csv(ARQUIVO_CSV, sep=';', encoding='utf-8-sig')
    print(f"✅ Sucesso! {len(df):,} partidas de mata-mata carregadas na memória.\n")
except FileNotFoundError:
    print(f"❌ Erro: O arquivo '{ARQUIVO_CSV}' não foi encontrado na pasta atual.")
    exit()

# ==============================================================================
# 2. FUNÇÕES DE EXPLORAÇÃO DE DADOS
# ==============================================================================

def buscar_campanha_campeao(nome_selecao):
    simulacoes_vencedoras = df[df['Campeao_da_Simulacao'] == nome_selecao]['Simulacao_ID'].unique()
    
    if len(simulacoes_vencedoras) == 0:
        print(f"😔 Infelizmente, {nome_selecao} não ganhou nenhuma das Copas simuladas.")
        return
    
    id_sorteado = random.choice(simulacoes_vencedoras)
    df_copa = df[df['Simulacao_ID'] == id_sorteado]
    
    print("=" * 80)
    print(f"🏆 A JORNADA ÉPICA DE {nome_selecao.upper()} (Simulação ID: {id_sorteado})")
    print(f"-> Em {len(simulacoes_vencedoras)} universos, eles foram campeões. Aqui está o caminho de um deles:")
    print("=" * 80)
    
    fases_ordem = ['Round of 32', 'Oitavas de Final', 'Quartas de Final', 'Semifinais', 'Grande Final']
    
    for fase in fases_ordem:
        jogos_fase = df_copa[df_copa['Fase'] == fase]
        if not jogos_fase.empty:
            print(f"\n✨ --- {fase} --- ✨")
            for _, jogo in jogos_fase.iterrows():
                destaque = "👉 " if nome_selecao in [jogo['Time_A'], jogo['Time_B']] else "   "
                print(f"{destaque}[{jogo['ID_Jogo']}] {jogo['Time_A']} {jogo['Placar']} {jogo['Time_B']}")

def analisar_confronto_direto(time1, time2):
    jogos = df[
        ((df['Time_A'] == time1) & (df['Time_B'] == time2)) | 
        ((df['Time_A'] == time2) & (df['Time_B'] == time1))
    ]
    
    total_jogos = len(jogos)
    if total_jogos == 0:
        print(f"\n⚽ {time1} e {time2} nunca se enfrentaram no mata-mata em todas essas simulações.")
        return

    vitorias_time1 = len(jogos[jogos['Vencedor'] == time1])
    vitorias_time2 = len(jogos[jogos['Vencedor'] == time2])
    
    print("\n" + "=" * 80)
    print(f"⚔️ RETROSPECTO DO MULTIVERSO: {time1.upper()} vs {time2.upper()}")
    print("=" * 80)
    print(f"Total de confrontos no mata-mata: {total_jogos:,}")
    print(f"Vitórias do {time1}: {vitorias_time1:,} ({(vitorias_time1/total_jogos)*100:.1f}%)")
    print(f"Vitórias do {time2}: {vitorias_time2:,} ({(vitorias_time2/total_jogos)*100:.1f}%)")
    
    fase_comum = jogos['Fase'].mode()[0]
    print(f"Fase em que mais se esbarraram: {fase_comum}")

def finais_mais_repetidas(top_n=5):
    finais = df[df['Fase'] == 'Grande Final'].copy()
    finais['Confronto'] = finais.apply(lambda row: " vs ".join(sorted([row['Time_A'], row['Time_B']])), axis=1)
    contagem_finais = finais['Confronto'].value_counts().head(top_n)
    
    print("\n" + "=" * 80)
    print("🏟️ AS GRANDES FINAIS MAIS COMUNS DO MULTIVERSO")
    print("=" * 80)
    pos = 1
    for confronto, quantidade in contagem_finais.items():
        print(f"{pos}º Lugar: {confronto} -> Aconteceu {quantidade:,} vezes")
        pos += 1

def listar_ids_campeao(nome_selecao):
    simulacoes_vencedoras = df[df['Campeao_da_Simulacao'] == nome_selecao]['Simulacao_ID'].unique()
    total_vitorias = len(simulacoes_vencedoras)
    
    if total_vitorias == 0:
        print(f"\n😔 {nome_selecao} não ganhou nenhuma das Copas simuladas.")
        return
        
    print("\n" + "=" * 80)
    print(f"🏆 {nome_selecao.upper()} FOI CAMPEÃ EM {total_vitorias:,} SIMULAÇÕES!")
    print("=" * 80)
    
    limite_exibicao = 50
    ids_amostra = list(simulacoes_vencedoras[:limite_exibicao])
    
    print(f"Aqui estão os IDs exatos das simulações onde isso aconteceu:")
    print(ids_amostra)
    
    if total_vitorias > limite_exibicao:
        print(f"\n... e mais {total_vitorias - limite_exibicao:,} outros IDs que foram omitidos.")
        
    print("\n💡 DICA: Escolha um número dessa lista, abra seu Excel, e filtre a coluna 'Simulacao_ID' por ele para ver a tabela completa!")

def ranking_geral_campeoes():
    finais = df[df['Fase'] == 'Grande Final']
    ranking = finais['Vencedor'].value_counts()
    
    print("\n" + "=" * 80)
    print("🥇 RANKING GERAL DE TÍTULOS (TODAS AS SIMULAÇÕES)")
    print("=" * 80)
    
    pos = 1
    for pais, titulos in ranking.items():
        porcentagem = (titulos / len(finais)) * 100
        print(f"{pos}º Lugar: {pais.ljust(16)} -> {titulos:>6,} títulos ({porcentagem:>5.2f}%)")
        pos += 1
        
    print("-" * 80)
    print(f"Total de Copas processadas neste ranking: {len(finais):,}")

# ==============================================================================
# 3. MÓDULO VISUAL: POISSON
# ==============================================================================
def calcular_lambda(elo_a, elo_b, media_gols_torneio=2.69):
    # 1. Calcula a probabilidade exata baseada na fórmula do ELO
    prob_a = 1 / (1 + 10 ** ((elo_b - elo_a) / 400))
    prob_b = 1 - prob_a
    
    # 2. Fatiamento real: Multiplica a chance de vitória pela média de gols
    lambda_a = media_gols_torneio * prob_a
    lambda_b = media_gols_torneio * prob_b
    
    # Garante um piso mínimo minúsculo apenas para o gráfico não bugar se a zebra for muito fraca
    return max(0.1, lambda_a), max(0.1, lambda_b)

def gerar_grafico_poisson(time_a, elo_a, time_b, elo_b):
    lambda_a, lambda_b = calcular_lambda(elo_a, elo_b)
    gols = np.arange(0, 7)
    
    prob_a = poisson.pmf(gols, lambda_a) * 100
    prob_b = poisson.pmf(gols, lambda_b) * 100
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Distribuição de Poisson: {time_a} vs {time_b}\n(ELO: {elo_a} vs {elo_b})", 
                 fontsize=20, fontweight='bold', color='#10b981', y=1.05)

    # Gráfico Time A
    sns.barplot(x=gols, y=prob_a, ax=ax1, color='#10b981', alpha=0.9)
    ax1.set_title(f"Probabilidade - {time_a}\n(Lambda: {lambda_a:.2f})", color='white')
    ax1.set_xlabel("Número de Gols")
    ax1.set_ylabel("Probabilidade (%)")
    ax1.set_ylim(0, 50)
    for p in ax1.patches:
        ax1.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()), 
                     ha='center', va='bottom', fontsize=12, color='white', xytext=(0, 5), textcoords='offset points')

    # Gráfico Time B
    sns.barplot(x=gols, y=prob_b, ax=ax2, color='#ef4444', alpha=0.9)
    ax2.set_title(f"Probabilidade - {time_b}\n(Lambda: {lambda_b:.2f})", color='white')
    ax2.set_xlabel("Número de Gols")
    ax2.set_ylabel("Probabilidade (%)")
    ax2.set_ylim(0, 50)
    for p in ax2.patches:
        ax2.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()), 
                     ha='center', va='bottom', fontsize=12, color='white', xytext=(0, 5), textcoords='offset points')

    sns.despine()
    plt.tight_layout()
    
    nome_arquivo = f"poisson_{time_a}_x_{time_b}.png".replace(" ", "_").lower()
    plt.savefig(nome_arquivo, dpi=300, bbox_inches='tight', transparent=False)
    
    print("\n" + "=" * 80)
    print(f"✅ SUCESSO! Gráfico gerado e salvo como '{nome_arquivo}' na pasta atual.")
    print("=" * 80)
    plt.show()

# ==============================================================================
# 4. MENU
# ==============================================================================
if __name__ == "__main__":
    while True:
        print("\n" + "-" * 50)
        print("🔍 O QUE VOCÊ DESEJA EXPLORAR PARA O VÍDEO?")
        print("1. Ver a jornada campeã de uma zebra (ou qualquer time)")
        print("2. Ver o histórico de um confronto direto (Ex: Brasil x França)")
        print("3. Ver o Top 5 das finais que mais aconteceram")
        print("4. Listar os IDs exatos onde uma Seleção foi campeã")
        print("5. Ver o Ranking Geral de Campeões (Todos os países)")
        print("6. 📊 GERAR GRÁFICO: Distribuição de Poisson (Para o Vídeo)")
        print("7. Sair")
        
        escolha = input("Digite o número da opção (1-7): ")
        
        if escolha == '1':
            time_alvo = input("Digite o nome exato da Seleção (ex: Curacao, Brasil, Panama): ")
            buscar_campanha_campeao(time_alvo)
            
        elif escolha == '2':
            t1 = input("Digite o nome da primeira Seleção: ")
            t2 = input("Digite o nome da segunda Seleção: ")
            analisar_confronto_direto(t1, t2)
            
        elif escolha == '3':
            finais_mais_repetidas(5)
            
        elif escolha == '4':
            time_alvo = input("Digite o nome exato da Seleção para ver os IDs: ")
            listar_ids_campeao(time_alvo)
            
        elif escolha == '5':
            ranking_geral_campeoes()
            
        elif escolha == '6':
            print("\n--- GERADOR DE GRÁFICOS DE POISSON ---")
            time_a = input("Nome da Seleção A (Favorita): ")
            elo_a = float(input(f"Digite o ELO atual de {time_a} (ex: 2000): "))
            time_b = input("Nome da Seleção B (Zebra): ")
            elo_b = float(input(f"Digite o ELO atual de {time_b} (ex: 1600): "))
            gerar_grafico_poisson(time_a, elo_a, time_b, elo_b)
            
        elif escolha == '7':
            print("Saindo do explorador... Boa gravação do vídeo!")
            break
        else:
            print("Opção inválida, tente novamente.")