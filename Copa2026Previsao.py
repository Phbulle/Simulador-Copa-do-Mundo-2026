import pandas as pd
import numpy as np
from scipy.stats import poisson
import itertools
from collections import Counter, defaultdict

# ==============================================================================
# 1. BASE DE DADOS INICIAL DAS SELEÇÕES
# ==============================================================================
dados_times = {
    'Time': ['Mexico', 'Africa do Sul', 'Coreia do Sul', 'Rep. Tcheca',
            'Canada', 'Bosnia', 'Qatar', 'Suica',
            'Brasil', 'Marrocos', 'Haiti', 'Escocia',
            'EUA', 'Paraguai', 'Australia', 'Turquia',
            'Alemanha', 'Curacao', 'Costa do Marfim', 'Equador',
            'Holanda', 'Japão', 'Suecia', 'Tunisia',
            'Belgica', 'Egito', 'Irã', 'Nova Zelândia',
            'Espanha', 'Cabo Verde', 'Arabia Saudita', 'Uruguai',
            'França', 'Senegal', 'Iraque', 'Noruega',
            'Argentina', 'Argelia', 'Austria', 'Jordania',
            'Portugal', 'Congo', 'Uzbequistao', 'Colombia',
            'Inglaterra', 'Croacia', 'Gana', 'Panama'],
    'Grupo': ['A', 'A', 'A', 'A','B', 'B', 'B', 'B', 'C', 'C', 'C', 'C', 'D', 'D', 'D', 'D','E','E','E','E','F','F','F','F','G','G','G','G','H','H','H','H', 'I','I','I','I', 'J','J','J','J', 'K','K','K','K','L','L','L','L'],
    'ELO_Inicial': [1868, 1517, 1756, 1733,
                    1784, 1591, 1423, 1894,
                    1988, 1822, 1532, 1770,
                    1733, 1833, 1775, 1902,
                    1925, 1433, 1676, 1935,
                    1961, 1906, 1719, 1636,
                    1867, 1699, 1764, 1585,
                    2165, 1576, 1566, 1892,
                    2081, 1866, 1608, 1912,
                    2113, 1743, 1827, 1685,
                    1984, 1655, 1727, 1975,
                    2020, 1930, 1503, 1733]
}

df_times = pd.DataFrame(dados_times)
dict_elos_originais = df_times.set_index('Time')['ELO_Inicial'].to_dict()

# ==============================================================================
# 2. MOTOR MATEMÁTICO (ELO, POISSON E ATUALIZAÇÃO DINÂMICA)
# ==============================================================================
def calcular_probabilidade_elo(elo_A, elo_B):
    prob_A = 1 / (1 + 10 ** ((elo_B - elo_A) / 400))
    prob_B = 1 - prob_A
    return prob_A, prob_B

def simular_placar(elo_A, elo_B, media_gols_torneio=2.69):
    prob_A, prob_B = calcular_probabilidade_elo(elo_A, elo_B)
    gols_A = poisson.rvs(mu=media_gols_torneio * prob_A)
    gols_B = poisson.rvs(mu=media_gols_torneio * prob_B)
    return gols_A, gols_B

def atualizar_elo(elo_A, elo_B, gols_A, gols_B, K=60):
    prob_A, prob_B = calcular_probabilidade_elo(elo_A, elo_B)
    if gols_A > gols_B:
        res_A, res_B = 1, 0
    elif gols_A < gols_B:
        res_A, res_B = 0, 1
    else:
        res_A, res_B = 0.5, 0.5
    novo_elo_A = elo_A + K * (res_A - prob_A)
    novo_elo_B = elo_B + K * (res_B - prob_B)
    return int(round(novo_elo_A)), int(round(novo_elo_B))

# ==============================================================================
# 3. GERENCIADORES E REGRAS DA COPA DO MUNDO
# ==============================================================================
def simular_fase_de_grupos(df_campeonato):
    df = df_campeonato.copy()
    df['ELO_Atual'] = df['ELO_Inicial'].astype('int64')
    df['Pontos'] = 0
    df['Saldo_Gols'] = 0
    df['Gols_Pro'] = 0
    
    for grupo in sorted(df['Grupo'].unique()):
        times_grupo = df[df['Grupo'] == grupo]['Time'].tolist()
        jogos = list(itertools.combinations(times_grupo, 2))
        
        for time_A, time_B in jogos:
            idx_A = df[df['Time'] == time_A].index[0]
            idx_B = df[df['Time'] == time_B].index[0]
            
            gols_A, gols_B = simular_placar(df.loc[idx_A, 'ELO_Atual'], df.loc[idx_B, 'ELO_Atual'])
            
            df.loc[idx_A, 'Gols_Pro'] += gols_A
            df.loc[idx_B, 'Gols_Pro'] += gols_B
            df.loc[idx_A, 'Saldo_Gols'] += (gols_A - gols_B)
            df.loc[idx_B, 'Saldo_Gols'] += (gols_B - gols_A)
            
            if gols_A > gols_B:
                df.loc[idx_A, 'Pontos'] += 3
            elif gols_A < gols_B:
                df.loc[idx_B, 'Pontos'] += 3
            else:
                df.loc[idx_A, 'Pontos'] += 1
                df.loc[idx_B, 'Pontos'] += 1
                
            df.loc[idx_A, 'ELO_Atual'], df.loc[idx_B, 'ELO_Atual'] = atualizar_elo(
                df.loc[idx_A, 'ELO_Atual'], df.loc[idx_B, 'ELO_Atual'], gols_A, gols_B
            )
            
    df = df.sort_values(by=['Grupo', 'Pontos', 'Saldo_Gols', 'Gols_Pro'], ascending=[True, False, False, False])
    return df

def definir_classificados_mata_mata(df_fase_grupos):
    primeiros = {}
    segundos = {}
    todos_terceiros = []
    
    for grupo, dados in df_fase_grupos.groupby('Grupo'):
        primeiros[grupo] = dados.iloc[0].to_dict()
        segundos[grupo] = dados.iloc[1].to_dict()
        todos_terceiros.append(dados.iloc[2].to_dict())
        
    df_terceiros = pd.DataFrame(todos_terceiros)
    df_melhores_terceiros = df_terceiros.sort_values(
        by=['Pontos', 'Saldo_Gols', 'Gols_Pro'], ascending=False
    ).head(8)
    
    dict_terceiros = df_melhores_terceiros.set_index('Grupo').to_dict(orient='index')
    for grp, dados in dict_terceiros.items():
        dados['Grupo'] = grp
        
    return primeiros, segundos, dict_terceiros

def simular_jogo_mata_mata(time_A_orig, time_B_orig):
    time_A = time_A_orig.copy()
    time_B = time_B_orig.copy()
    
    # Simula o placar baseado no ELO atual
    gols_A, gols_B = simular_placar(time_A['ELO_Atual'], time_B['ELO_Atual'])
    
    # Atualiza o ELO pós-jogo
    novo_elo_A, novo_elo_B = atualizar_elo(time_A['ELO_Atual'], time_B['ELO_Atual'], gols_A, gols_B)
    time_A['ELO_Atual'] = novo_elo_A
    time_B['ELO_Atual'] = novo_elo_B
    
    placar_str = f"{gols_A} x {gols_B}"
    
    # Verifica o vencedor e adiciona marcação de pênaltis se der empate
    if gols_A > gols_B:
        return time_A, placar_str
    elif gols_B > gols_A:
        return time_B, placar_str
    else:
        prob_A, _ = calcular_probabilidade_elo(time_A['ELO_Atual'], time_B['ELO_Atual'])
        if np.random.rand() < prob_A:
            placar_str += f" (pên: {time_A['Time']})"
            return time_A, placar_str
        else:
            placar_str += f" (pên: {time_B['Time']})"
            return time_B, placar_str
        
# ==============================================================================
# 3.1 ALOCADOR DE TERCEIROS
# ==============================================================================
def alocar_terceiros_dinamicamente(terceiros_dict):
    # Pega as letras dos 8 grupos que se classificaram em terceiro nesta rodada
    grupos_disponiveis = sorted(list(terceiros_dict.keys()))
    
    # A Bíblia do Chaveamento: As regras exatas que você enviou
    regras_fifa = {
        'M79': ['C', 'E', 'F', 'H', 'I'], # 1º do Grupo A x 3º de (C, E, F, H, I)
        'M85': ['E', 'F', 'G', 'I', 'J'], # 1º do Grupo B x 3º de (E, F, G, I, J)
        'M81': ['B', 'E', 'F', 'I', 'J'], # 1º do Grupo D x 3º de (B, E, F, I, J)
        'M74': ['A', 'B', 'C', 'D', 'F'], # 1º do Grupo E x 3º de (A, B, C, D, F)
        'M82': ['A', 'E', 'H', 'I', 'J'], # 1º do Grupo G x 3º de (A, E, H, I, J)
        'M77': ['C', 'D', 'F', 'G', 'H'], # 1º do Grupo I x 3º de (C, D, F, G, H)
        'M87': ['D', 'E', 'I', 'J', 'L'], # 1º do Grupo K x 3º de (D, E, I, J, L)
        'M80': ['E', 'H', 'I', 'J', 'K']  # 1º do Grupo L x 3º de (E, H, I, J, K)
    }

    alocacao_final = {}

    def resolver_chaveamento(jogos_restantes, grupos_sobrando):
        if not jogos_restantes:
            return True 

        jogo_atual = jogos_restantes[0]
        grupos_permitidos = regras_fifa[jogo_atual]

        for g in grupos_sobrando:
            # Verifica se o grupo do terceiro colocado faz parte da lista permitida para este jogo
            if g in grupos_permitidos:
                alocacao_final[jogo_atual] = terceiros_dict[g]
                
                # Remove o grupo usado e tenta preencher o próximo jogo
                novos_grupos = [x for x in grupos_sobrando if x != g]
                if resolver_chaveamento(jogos_restantes[1:], novos_grupos):
                    return True
                    
        return False 

    
    lista_jogos = list(regras_fifa.keys())
    resolver_chaveamento(lista_jogos, grupos_disponiveis)

   
    return (alocacao_final['M74'], alocacao_final['M77'], alocacao_final['M81'], 
            alocacao_final['M82'], alocacao_final['M79'], alocacao_final['M80'], 
            alocacao_final['M85'], alocacao_final['M87'])

# ==============================================================================
# 4. SIMULAÇÃO COPA ÚNICA COM HISTÓRICO VISUAL
# ==============================================================================
def simular_campeonato_completo_com_historico(df_inicial):
    historico_mata_mata = {}
    df_grupos = simular_fase_de_grupos(df_inicial)
    df_grupos['Posicao'] = df_grupos.groupby('Grupo').cumcount() + 1
    
    primeiros, segundos, terceiros = definir_classificados_mata_mata(df_grupos)
    t_M74, t_M77, t_M81, t_M82, t_M79, t_M80, t_M85, t_M87 = alocar_terceiros_dinamicamente(terceiros)
    
    def rodar_e_registrar(time_A_orig, time_B_orig, id_jogo):
        time_A = time_A_orig.copy()
        time_B = time_B_orig.copy()
        gols_A, gols_B = simular_placar(time_A['ELO_Atual'], time_B['ELO_Atual'])
        novo_elo_A, novo_elo_B = atualizar_elo(time_A['ELO_Atual'], time_B['ELO_Atual'], gols_A, gols_B)
        time_A['ELO_Atual'], time_B['ELO_Atual'] = novo_elo_A, novo_elo_B
        
        if gols_A > gols_B:
            vencedor = time_A
            placar_str = f"{gols_A} x {gols_B}"
        elif gols_B > gols_A:
            vencedor = time_B
            placar_str = f"{gols_A} x {gols_B}"
        else:
            prob_A, _ = calcular_probabilidade_elo(time_A['ELO_Atual'], time_B['ELO_Atual'])
            vencedor = time_A if np.random.rand() < prob_A else time_B
            placar_str = f"{gols_A} x {gols_B} (pên: {vencedor['Time']})"
            
        return vencedor, f"[{id_jogo}] {time_A['Time']} {placar_str} {time_B['Time']}"

    # --- CHAVEAMENTO OFICIAL ---
    R32 = {}; r32_l = []
    R32['M74'], log = rodar_e_registrar(primeiros['E'], t_M74, 'M74'); r32_l.append(log)
    R32['M77'], log = rodar_e_registrar(primeiros['I'], t_M77, 'M77'); r32_l.append(log)
    R32['M73'], log = rodar_e_registrar(segundos['A'], segundos['B'], 'M73'); r32_l.append(log)
    R32['M75'], log = rodar_e_registrar(primeiros['F'], segundos['C'], 'M75'); r32_l.append(log)
    R32['M83'], log = rodar_e_registrar(segundos['K'], segundos['L'], 'M83'); r32_l.append(log)
    R32['M84'], log = rodar_e_registrar(primeiros['H'], segundos['J'], 'M84'); r32_l.append(log)
    R32['M81'], log = rodar_e_registrar(primeiros['D'], t_M81, 'M81'); r32_l.append(log)
    R32['M82'], log = rodar_e_registrar(primeiros['G'], t_M82, 'M82'); r32_l.append(log)
    R32['M76'], log = rodar_e_registrar(primeiros['C'], segundos['F'], 'M76'); r32_l.append(log)
    R32['M78'], log = rodar_e_registrar(segundos['E'], segundos['I'], 'M78'); r32_l.append(log)
    R32['M79'], log = rodar_e_registrar(primeiros['A'], t_M79, 'M79'); r32_l.append(log)
    R32['M80'], log = rodar_e_registrar(primeiros['L'], t_M80, 'M80'); r32_l.append(log)
    R32['M86'], log = rodar_e_registrar(primeiros['J'], segundos['H'], 'M86'); r32_l.append(log)
    R32['M88'], log = rodar_e_registrar(segundos['D'], segundos['G'], 'M88'); r32_l.append(log)
    R32['M85'], log = rodar_e_registrar(primeiros['B'], t_M85, 'M85'); r32_l.append(log)
    R32['M87'], log = rodar_e_registrar(primeiros['K'], t_M87, 'M87'); r32_l.append(log)
    historico_mata_mata['Round_of_32'] = r32_l

    Oitavas = {}; oit_l = []
    Oitavas['M89'], log = rodar_e_registrar(R32['M74'], R32['M77'], 'M89'); oit_l.append(log)
    Oitavas['M90'], log = rodar_e_registrar(R32['M73'], R32['M75'], 'M90'); oit_l.append(log)
    Oitavas['M93'], log = rodar_e_registrar(R32['M83'], R32['M84'], 'M93'); oit_l.append(log)
    Oitavas['M94'], log = rodar_e_registrar(R32['M81'], R32['M82'], 'M94'); oit_l.append(log)
    Oitavas['M91'], log = rodar_e_registrar(R32['M76'], R32['M78'], 'M91'); oit_l.append(log)
    Oitavas['M92'], log = rodar_e_registrar(R32['M79'], R32['M80'], 'M92'); oit_l.append(log)
    Oitavas['M95'], log = rodar_e_registrar(R32['M86'], R32['M88'], 'M95'); oit_l.append(log)
    Oitavas['M100'], log = rodar_e_registrar(R32['M85'], R32['M87'], 'M100'); oit_l.append(log)
    historico_mata_mata['Oitavas_de_Final'] = oit_l

    Quartas = {}; qua_l = []
    Quartas['M97'], log = rodar_e_registrar(Oitavas['M89'], Oitavas['M90'], 'M97'); qua_l.append(log)
    Quartas['M98'], log = rodar_e_registrar(Oitavas['M93'], Oitavas['M94'], 'M98'); qua_l.append(log)
    Quartas['M99'], log = rodar_e_registrar(Oitavas['M91'], Oitavas['M92'], 'M99'); qua_l.append(log)
    Quartas['M96'], log = rodar_e_registrar(Oitavas['M95'], Oitavas['M100'], 'M96'); qua_l.append(log)
    historico_mata_mata['Quartas_de_Final'] = qua_l

    Semifinais = {}; sem_l = []
    Semifinais['M101'], log = rodar_e_registrar(Quartas['M97'], Quartas['M98'], 'M101'); sem_l.append(log)
    Semifinais['M102'], log = rodar_e_registrar(Quartas['M99'], Quartas['M96'], 'M102'); sem_l.append(log)
    historico_mata_mata['Semifinais'] = sem_l

    campeao, log_final = rodar_e_registrar(Semifinais['M101'], Semifinais['M102'], 'M104')
    historico_mata_mata['Grande_Final'] = [log_final]
    
    return df_grupos, historico_mata_mata

# ==============================================================================
# 5. MOTOR DO MONTE CARLO
# ==============================================================================
def simular_campeonato_estatistico(df_inicial):
    fase_eliminacao = {time: 'Fase de Grupos' for time in df_inicial['Time']}
    confrontos_disputados = {} # <--- NOVO: Vai guardar quem jogou cada partida
    
    df_grupos = simular_fase_de_grupos(df_inicial)
    df_grupos['Posicao'] = df_grupos.groupby('Grupo').cumcount() + 1
    posicoes_rodada = df_grupos[['Time', 'Grupo', 'Posicao']].to_dict(orient='records')
    
    primeiros, segundos, terceiros = definir_classificados_mata_mata(df_grupos)
    t_M74, t_M77, t_M81, t_M82, t_M79, t_M80, t_M85, t_M87 = alocar_terceiros_dinamicamente(terceiros)
    
    times_no_mata_mata = list(primeiros.values()) + list(segundos.values()) + [t_M74, t_M77, t_M81, t_M82, t_M79, t_M80, t_M85, t_M87]
    for t in times_no_mata_mata: fase_eliminacao[t['Time']] = 'Round of 32'

    # Função auxiliar para rodar o jogo e já registrar os times, o placar e o vencedor
    def registrar_jogo(time_A, time_B, id_jogo):
        vencedor, placar_jogo = simular_jogo_mata_mata(time_A, time_B)
        confrontos_disputados[id_jogo] = {
            'Time_A': time_A['Time'], 
            'Time_B': time_B['Time'], 
            'Placar': placar_jogo,
            'Vencedor': vencedor['Time']
        }
        return vencedor

    R32 = {}
    R32['M74'] = registrar_jogo(primeiros['E'], t_M74, 'M74')
    R32['M77'] = registrar_jogo(primeiros['I'], t_M77, 'M77')
    R32['M73'] = registrar_jogo(segundos['A'], segundos['B'], 'M73')
    R32['M75'] = registrar_jogo(primeiros['F'], segundos['C'], 'M75')
    R32['M83'] = registrar_jogo(segundos['K'], segundos['L'], 'M83')
    R32['M84'] = registrar_jogo(primeiros['H'], segundos['J'], 'M84')
    R32['M81'] = registrar_jogo(primeiros['D'], t_M81, 'M81')
    R32['M82'] = registrar_jogo(primeiros['G'], t_M82, 'M82')
    R32['M76'] = registrar_jogo(primeiros['C'], segundos['F'], 'M76')
    R32['M78'] = registrar_jogo(segundos['E'], segundos['I'], 'M78')
    R32['M79'] = registrar_jogo(primeiros['A'], t_M79, 'M79')
    R32['M80'] = registrar_jogo(primeiros['L'], t_M80, 'M80')
    R32['M86'] = registrar_jogo(primeiros['J'], segundos['H'], 'M86')
    R32['M88'] = registrar_jogo(segundos['D'], segundos['G'], 'M88')
    R32['M85'] = registrar_jogo(primeiros['B'], t_M85, 'M85')
    R32['M87'] = registrar_jogo(primeiros['K'], t_M87, 'M87')
    for v in R32.values(): fase_eliminacao[v['Time']] = 'Oitavas de Final'

    Oitavas = {}
    Oitavas['M89'] = registrar_jogo(R32['M74'], R32['M77'], 'M89')
    Oitavas['M90'] = registrar_jogo(R32['M73'], R32['M75'], 'M90')
    Oitavas['M93'] = registrar_jogo(R32['M83'], R32['M84'], 'M93')
    Oitavas['M94'] = registrar_jogo(R32['M81'], R32['M82'], 'M94')
    Oitavas['M91'] = registrar_jogo(R32['M76'], R32['M78'], 'M91')
    Oitavas['M92'] = registrar_jogo(R32['M79'], R32['M80'], 'M92')
    Oitavas['M95'] = registrar_jogo(R32['M86'], R32['M88'], 'M95')
    Oitavas['M100'] = registrar_jogo(R32['M85'], R32['M87'], 'M100')
    for v in Oitavas.values(): fase_eliminacao[v['Time']] = 'Quartas de Final'

    Quartas = {}
    Quartas['M97'] = registrar_jogo(Oitavas['M89'], Oitavas['M90'], 'M97')
    Quartas['M98'] = registrar_jogo(Oitavas['M93'], Oitavas['M94'], 'M98')
    Quartas['M99'] = registrar_jogo(Oitavas['M91'], Oitavas['M92'], 'M99')
    Quartas['M96'] = registrar_jogo(Oitavas['M95'], Oitavas['M100'], 'M96')
    for v in Quartas.values(): fase_eliminacao[v['Time']] = 'Semifinais'

    Semifinais = {}
    Semifinais['M101'] = registrar_jogo(Quartas['M97'], Quartas['M98'], 'M101')
    Semifinais['M102'] = registrar_jogo(Quartas['M99'], Quartas['M96'], 'M102')
    for v in Semifinais.values(): fase_eliminacao[v['Time']] = 'Vice-Campeão'

    campeao = registrar_jogo(Semifinais['M101'], Semifinais['M102'], 'M104')
    fase_eliminacao[campeao['Time']] = 'Campeão'
    
    return fase_eliminacao, posicoes_rodada, confrontos_disputados

# ==============================================================================
# BLOCO DE EXECUÇÃO PRINCIPAL
# ==============================================================================
if __name__ == '__main__':
    
    # --- PARTE 1: EXECUÇÃO TESTE ISOLADO ---
    print("=" * 80)
    print("🎬 SIMULANDO UMA COPA DO MUNDO ALEATORIA")
    print("=" * 80)

    df_p_grupos, res_eliminatorios = simular_campeonato_completo_com_historico(df_times)

    colunas_exibicao = ['Posicao', 'Time', 'Grupo', 'Pontos', 'Saldo_Gols', 'Gols_Pro', 'ELO_Atual']
    for grupo in sorted(df_p_grupos['Grupo'].unique()):
        print(f"\n--- GRUPO {grupo} ---")
        print(df_p_grupos[df_p_grupos['Grupo'] == grupo][colunas_exibicao].to_string(index=False))

    print("\n" + "=" * 80)
    print("🏅 REPESCAGEM DA COPA ISOLADA: QUEM AVANÇOU EM 3º LUGAR?")
    print("=" * 80)
    lista_todos_terceiros = [dados.iloc[2] for _, dados in df_p_grupos.groupby('Grupo')]
    df_repescagem = pd.DataFrame(lista_todos_terceiros).sort_values(by=['Pontos', 'Saldo_Gols', 'Gols_Pro'], ascending=False).reset_index(drop=True)
    df_repescagem['Status'] = ['CLASSIFICADO' if i < 8 else 'ELIMINADO' for i in range(len(df_repescagem))]
    df_repescagem['Pos_Repescagem'] = df_repescagem.index + 1
    print(df_repescagem[['Pos_Repescagem', 'Time', 'Grupo', 'Pontos', 'Saldo_Gols', 'Gols_Pro', 'Status']].to_string(index=False))

    print("\n" + "=" * 80)
    print("🔥 CHAVEAMENTO E PLACARES DO MATA-MATA DA COPA ISOLADA")
    print("=" * 80)
    fases_print = ['Round_of_32', 'Oitavas_de_Final', 'Quartas_de_Final', 'Semifinais', 'Grande_Final']
    nomes_print = ['ROUND OF 32 (16 avos)', 'OITAVAS DE FINAL', 'QUARTAS DE FINAL', 'SEMIFINAIS', 'GRANDE FINAL']
    for fase, nome_limpo in zip(fases_print, nomes_print):
        print(f"\n✨ --- {nome_limpo} --- ✨")
        for jogo in res_eliminatorios[fase]: print(f"  {jogo}")

    # --------------------------------------------------------------------------
    # PARTE 2: EXECUÇÃO DO LOOP DE MONTE CARLO (100.000 COPAS)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("🤖 INICIANDO MONTE CARLO EM MASSA PARA COMPILAR AS PROBABILIDADES")
    print("=" * 80)

    N_SIMULACOES = 100000
    fases_colunas = ['Fase de Grupos', 'Round of 32', 'Oitavas de Final', 'Quartas de Final', 'Semifinais', 'Vice-Campeão', 'Campeão']

    df_fases_acumulado = pd.DataFrame(0, index=df_times['Time'], columns=fases_colunas)
    df_pos_grupos_acumulado = pd.DataFrame(0, index=df_times['Time'], columns=[1, 2, 3, 4])
    contagem_posicoes = defaultdict(lambda: defaultdict(int)) 
    
    historico_todas_simulacoes = [] 

    # Função auxiliar para classificar a fase no CSV
    def get_fase_nome(id_jogo):
        num = int(id_jogo[1:])
        if 73 <= num <= 88: return 'Round of 32'
        if 89 <= num <= 95 or num == 100: return 'Oitavas de Final'
        if 96 <= num <= 99: return 'Quartas de Final'
        if 101 <= num <= 102: return 'Semifinais'
        if num == 104: return 'Grande Final'
        return 'Outro'

    for i in range(N_SIMULACOES):
        if i % 2000 == 0 and i > 0: print(f"Tabulando estatísticas da Copa {i}...")
        fases_r, pos_r, confrontos_r = simular_campeonato_estatistico(df_times)
        
        for t in df_times['Time']:
            df_fases_acumulado.loc[t, fases_r[t]] += 1
            
        for registro in pos_r:
            nome_t = registro['Time']
            grp_t = registro['Grupo']
            p_t = registro['Posicao']
            df_pos_grupos_acumulado.loc[nome_t, p_t] += 1
            contagem_posicoes[grp_t][(p_t, nome_t)] += 1

        campeao_simulacao = confrontos_r['M104']['Vencedor']
        for id_jogo, info in confrontos_r.items():
            historico_todas_simulacoes.append({
                'Simulacao_ID': i + 1,
                'Campeao_da_Simulacao': campeao_simulacao,
                'Fase': get_fase_nome(id_jogo),
                'ID_Jogo': id_jogo,
                'Time_A': info['Time_A'],
                'Time_B': info['Time_B'],
                'Placar': info['Placar'],   
                'Vencedor': info['Vencedor']
            })

    df_fases_porcento = (df_fases_acumulado / N_SIMULACOES) * 100
    df_pos_grupos_porcento = (df_pos_grupos_acumulado / N_SIMULACOES) * 100

    df_avancos = df_times.copy().set_index('Time')
    df_avancos['Chance_Avancar'] = 100 - df_fases_porcento['Fase de Grupos']
    df_avancos['1º_Lugar'] = df_pos_grupos_porcento[1]
    df_avancos['2º_Lugar'] = df_pos_grupos_porcento[2]
    df_avancos['3º_Lugar'] = df_pos_grupos_porcento[3]

    print("\n" + "=" * 80)
    print("📊 MATRIZ DE PROBABILIDADES (% de queda por fase)")
    print("=" * 80)
    print(df_fases_porcento.sort_values(by='Campeão', ascending=False).map(lambda x: f"{x:.2f}%"))

    # --------------------------------------------------------------------------
    # PARTE 3: ÁRVORE DETERMINÍSTICA DOS FAVORITOS POR CONFRONTO
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("🔮 ÁRVORE DOS FAVORITOS POR VAGA: CHANCE INDIVIDUAL CONFRONTO A CONFRONTO")
    print("=" * 80)

    primeiros_favoritos = {}
    segundos_favoritos = {}
    terceiros_candidatos = {}

    # Dicionário rápido para sabermos a qual grupo real cada time pertence
    team_to_group = df_times.set_index('Time')['Grupo'].to_dict()

    for grupo in sorted(df_times['Grupo'].unique()):
        vagas_grupo = contagem_posicoes[grupo]
        
        # 1. Escolhe o 1º colocado (O mais frequente na posição 1)
        cands_1 = [(t, f) for (p, t), f in vagas_grupo.items() if p == 1]
        t1 = max(cands_1, key=lambda x: x[1])[0]
        primeiros_favoritos[grupo] = {'Time': t1}
        
        # 2. Escolhe o 2º colocado (O mais frequente, EXCLUINDO o que já foi 1º)
        cands_2 = [(t, f) for (p, t), f in vagas_grupo.items() if p == 2 and t != t1]
        t2 = max(cands_2, key=lambda x: x[1])[0]
        segundos_favoritos[grupo] = {'Time': t2}
        
        # 3. Escolhe o 3º colocado (O mais frequente, EXCLUINDO os que já foram 1º ou 2º)
        cands_3 = [(t, f) for (p, t), f in vagas_grupo.items() if p == 3 and t not in [t1, t2]]
        if cands_3:
            t3 = max(cands_3, key=lambda x: x[1])[0]
            f3 = max(cands_3, key=lambda x: x[1])[1]
            terceiros_candidatos[t3] = f3

    # Pega os 8 times que mais vezes caíram em 3º lugar em todo o torneio
    top_8_terceiros_nomes = sorted(terceiros_candidatos, key=terceiros_candidatos.get, reverse=True)[:8]

    dict_terceiros_bracket = {}
    for t in top_8_terceiros_nomes:
        grp_real = team_to_group[t]
        dict_terceiros_bracket[grp_real] = {'Time': t}

    P = primeiros_favoritos
    S = segundos_favoritos
    relatorio_arvore = []

    def calcular_confronto_direto(id_jogo, fase_nome, tA, tB):
        prob_A, prob_B = calcular_probabilidade_elo(dict_elos_originais[tA], dict_elos_originais[tB])
        print(f"  [{id_jogo}] {tA} ({prob_A*100:.1f}%) vs {tB} ({prob_B*100:.1f}%)")
        venc = tA if prob_A > prob_B else tB
        return venc, {
            'Fase': fase_nome, 'ID_Jogo': id_jogo, 
            'Time_A': tA, 'Prob_Vitoria_A': f"{prob_A*100:.2f}%", 
            'Time_B': tB, 'Prob_Vitoria_B': f"{prob_B*100:.2f}%", 
            'Vencedor_Projetado': venc
        }

   
    t_M74, t_M77, t_M81, t_M82, t_M79, t_M80, t_M85, t_M87 = alocar_terceiros_dinamicamente(dict_terceiros_bracket)

    print("\n✨ --- ROUND OF 32 (16 avos) --- ✨")
    v_M74, log = calcular_confronto_direto('M74', 'Round of 32', P['E']['Time'], t_M74['Time']); relatorio_arvore.append(log)
    v_M77, log = calcular_confronto_direto('M77', 'Round of 32', P['I']['Time'], t_M77['Time']); relatorio_arvore.append(log)
    v_M73, log = calcular_confronto_direto('M73', 'Round of 32', S['A']['Time'], S['B']['Time']); relatorio_arvore.append(log)
    v_M75, log = calcular_confronto_direto('M75', 'Round of 32', P['F']['Time'], S['C']['Time']); relatorio_arvore.append(log)
    v_M83, log = calcular_confronto_direto('M83', 'Round of 32', S['K']['Time'], S['L']['Time']); relatorio_arvore.append(log)
    v_M84, log = calcular_confronto_direto('M84', 'Round of 32', P['H']['Time'], S['J']['Time']); relatorio_arvore.append(log)
    v_M81, log = calcular_confronto_direto('M81', 'Round of 32', P['D']['Time'], t_M81['Time']); relatorio_arvore.append(log)
    v_M82, log = calcular_confronto_direto('M82', 'Round of 32', P['G']['Time'], t_M82['Time']); relatorio_arvore.append(log)
    v_M76, log = calcular_confronto_direto('M76', 'Round of 32', P['C']['Time'], S['F']['Time']); relatorio_arvore.append(log)
    v_M78, log = calcular_confronto_direto('M78', 'Round of 32', S['E']['Time'], S['I']['Time']); relatorio_arvore.append(log)
    v_M79, log = calcular_confronto_direto('M79', 'Round of 32', P['A']['Time'], t_M79['Time']); relatorio_arvore.append(log)
    v_M80, log = calcular_confronto_direto('M80', 'Round of 32', P['L']['Time'], t_M80['Time']); relatorio_arvore.append(log)
    v_M86, log = calcular_confronto_direto('M86', 'Round of 32', P['J']['Time'], S['H']['Time']); relatorio_arvore.append(log)
    v_M88, log = calcular_confronto_direto('M88', 'Round of 32', S['D']['Time'], S['G']['Time']); relatorio_arvore.append(log)
    v_M85, log = calcular_confronto_direto('M85', 'Round of 32', P['B']['Time'], t_M85['Time']); relatorio_arvore.append(log)
    v_M87, log = calcular_confronto_direto('M87', 'Round of 32', P['K']['Time'], t_M87['Time']); relatorio_arvore.append(log)

    print("\n✨ --- OITAVAS DE FINAL --- ✨")
    v_M89, log = calcular_confronto_direto('M89', 'Oitavas de Final', v_M74, v_M77); relatorio_arvore.append(log)
    v_M90, log = calcular_confronto_direto('M90', 'Oitavas de Final', v_M73, v_M75); relatorio_arvore.append(log)
    v_M93, log = calcular_confronto_direto('M93', 'Oitavas de Final', v_M83, v_M84); relatorio_arvore.append(log)
    v_M94, log = calcular_confronto_direto('M94', 'Oitavas de Final', v_M81, v_M82); relatorio_arvore.append(log)
    v_M91, log = calcular_confronto_direto('M91', 'Oitavas de Final', v_M76, v_M78); relatorio_arvore.append(log)
    v_M92, log = calcular_confronto_direto('M92', 'Oitavas de Final', v_M79, v_M80); relatorio_arvore.append(log)
    v_M95, log = calcular_confronto_direto('M95', 'Oitavas de Final', v_M86, v_M88); relatorio_arvore.append(log)
    v_M100, log = calcular_confronto_direto('M100', 'Oitavas de Final', v_M85, v_M87); relatorio_arvore.append(log)

    print("\n✨ --- QUARTAS DE FINAL --- ✨")
    v_M97, log = calcular_confronto_direto('M97', 'Quartas de Final', v_M89, v_M90); relatorio_arvore.append(log)
    v_M98, log = calcular_confronto_direto('M98', 'Quartas de Final', v_M93, v_M94); relatorio_arvore.append(log)
    v_M99, log = calcular_confronto_direto('M99', 'Quartas de Final', v_M91, v_M92); relatorio_arvore.append(log)
    v_M96, log = calcular_confronto_direto('M96', 'Quartas de Final', v_M95, v_M100); relatorio_arvore.append(log)

    print("\n✨ --- SEMIFINAIS --- ✨")
    v_M101, log = calcular_confronto_direto('M101', 'Semifinais', v_M97, v_M98); relatorio_arvore.append(log)
    v_M102, log = calcular_confronto_direto('M102', 'Semifinais', v_M99, v_M96); relatorio_arvore.append(log)

    print("\n✨ --- GRANDE FINAL --- ✨")
    campeao_final, log = calcular_confronto_direto('M104', 'Grande Final', v_M101, v_M102); relatorio_arvore.append(log)
    print(f"\n🏆 O Campeão projetado desta árvore de favoritos é: {campeao_final}")

    # --- PARTE 4: SALVAR CSV ---
    print("\n" + "=" * 80)
    print("💾 SALVANDO RELATÓRIOS ESTATÍSTICOS EM ARQUIVOS CSV...")
    print("=" * 80)
    
    df_fases_porcento.round(2).sort_values(by='Campeão', ascending=False).to_csv("1_matriz_probabilidades_fases.csv", sep=';', encoding='utf-8-sig')
    
    df_avancos.round(2).sort_values(by=['Grupo', 'Chance_Avancar'], ascending=[True, False]).to_csv("2_chances_classificacao_grupos.csv", sep=';', encoding='utf-8-sig')
    
    pd.DataFrame(relatorio_arvore).to_csv("3_arvore_favoritos_confrontos.csv", sep=';', index=False, encoding='utf-8-sig')
    
    df_fases_porcento[['Campeão']].round(2).sort_values(by='Campeão', ascending=False).to_csv("4_ranking_chances_titulo.csv", sep=';', encoding='utf-8-sig')

    pd.DataFrame(historico_todas_simulacoes).to_csv("5_historico_completo_todas_copas.csv", sep=';', index=False, encoding='utf-8-sig')

    print("\n🎉 O simulador oficial da Copa 2026 foi concluído com sucesso!")