import pickle
import pandas as pd

# Carregar os metadados salvos no treinamento
metadata = pickle.load(open('metadata_obesity.pkl', 'rb'))

# Montar a lista completa de colunas igual ao treinamento
nomes_colunas = metadata['colunas_numericas'] + metadata['colunas_onehot']

# Abrir o modelo treinado
cluster_obesity = pickle.load(open('cluster_obesity.pkl', 'rb'))

# Converter os centroides em dataframe
centroides = pd.DataFrame(cluster_obesity.cluster_centers_, columns=nomes_colunas)

# Segmentar o dataframe em colunas numéricas e colunas categóricas 
dados_num_norm = centroides[metadata['colunas_numericas']]
dados_cat_norm = centroides[metadata['colunas_onehot']]

# Desnormalizar as colunas numéricas 
## Carregar o normalizador que foi salvo durante o processamento
normalizador = pickle.load(open('normalizador_obesity.pkl', 'rb'))
dados_num = normalizador.inverse_transform(dados_num_norm)

dados_num = pd.DataFrame(dados_num, columns=dados_num_norm.columns)

dados_cat_dict = {}
for cat in metadata['colunas_categoricas']:
    cols_relacionadas = [c for c in dados_cat_norm.columns if c.startswith(f"{cat}_")]
   
    if cols_relacionadas:
        # idxmax retorna o nome da coluna com maior valor 
        categoria_dominante = dados_cat_norm[cols_relacionadas].idxmax(axis=1).str.replace(f"{cat}_", "")
        dados_cat_dict[cat] = categoria_dominante
dados_cat = pd.DataFrame(dados_cat_dict)

# Juntar os dois dataframes
cluster_obesity_dados = dados_num.join(dados_cat)
print(cluster_obesity_dados)
cluster_obesity_dados.to_csv('centroides_obesity_descricao.csv', index=False)

print("\n Descrição dos centroides salva em 'centroides_obesity_descricao.csv'")