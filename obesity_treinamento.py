import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import cdist
import pickle
import matplotlib.pyplot as plt
import math
import numpy as np

# Abrir o arquivo de dados
dados = pd.read_csv('ObesityDataSet_raw_and_data_sinthetic.csv', sep=',')

# Remover a coluna target para clustering não supervisionado
dados_features = dados.drop(columns=['NObeyesdad'])

# Separar atributos numéricos e categóricos
colunas_numericas = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
colunas_categoricas = [col for col in dados_features.columns if col not in colunas_numericas]

dados_num = dados_features[colunas_numericas]
dados_cat = dados_features[colunas_categoricas]

# Normalizar dados numéricos
scaler = MinMaxScaler()
normalizador = scaler.fit(dados_num)
# Salvar o modelo normalizador
pickle.dump(normalizador, open('normalizador_obesity.pkl', 'wb'))

# Normalizar os dados numéricos
dados_num_norm = normalizador.transform(dados_num)
dados_num_norm = pd.DataFrame(dados_num_norm, columns=dados_num.columns)



# Normalizar os dados categóricos
dados_cat_norm = pd.get_dummies(dados_cat, prefix_sep='_', dtype=int)

# Recompor o DataFrame com todos os dados normalizados
dados_norm = dados_num_norm.join(dados_cat_norm, how='left')
print("Dados normalizados - Shape:", dados_norm.shape)
print(dados_norm.head())
# Hiperparametrizar antes do treinamento 
distorcoes = []
k_range = range(1, 500) 

for i in k_range:
    # treinamento
    cluster_model = KMeans(n_clusters=i, random_state=42, n_init=10).fit(dados_norm)
    # calcular a distorção
    distorcao = sum(
        np.min(
            cdist(dados_norm, cluster_model.cluster_centers_, 'euclidean'), 
            axis=1
        )
    ) / dados_norm.shape[0]
    distorcoes.append(distorcao)
# Determinar o número ótimo de clusters
x0 = k_range[0]
y0 = distorcoes[0]
xn = k_range[-1]
yn = distorcoes[-1]

distancias = []
for i in range(len(distorcoes)):
    x = k_range[i]
    y = distorcoes[i]
    numerador = abs((yn - y0) * x - (xn - x0) * y + xn * y0 - yn * x0)
    denominador = math.sqrt((yn - y0)**2 + (xn - x0)**2)
    distancias.append(numerador / denominador)

numero_clusters_otimo = k_range[distancias.index(np.max(distancias))]
print("Número ótimo de clusters =", numero_clusters_otimo)

# Treinar e salvar o modelo de clusters com o número ótimo
cluster_obesity = KMeans(n_clusters=numero_clusters_otimo, random_state=42, n_init=10).fit(dados_norm)
pickle.dump(cluster_obesity, open('cluster_obesity.pkl', 'wb'))

# Salvar informações para uso dps
metadata = {
    'colunas_numericas': colunas_numericas,
    'colunas_categoricas': colunas_categoricas,
    'colunas_onehot': dados_cat_norm.columns.tolist(),
    'n_clusters': numero_clusters_otimo
}
pickle.dump(metadata, open('metadata_obesity.pkl', 'wb'))

print(" Modelo treinado e salvo com sucesso!")
print(f" {numero_clusters_otimo} clusters identificados")