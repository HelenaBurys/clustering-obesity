import pickle
import pandas as pd

# Carregar metadados salvos no treinamento para obter a lista exata de colunas
metadata = pickle.load(open('metadata_obesity.pkl', 'rb'))
todas_colunas = metadata['colunas_numericas'] + metadata['colunas_onehot']

# O pandas tem um metodo chamado concat()
paciente_normalizado = pd.DataFrame(columns=todas_colunas)

# No sistema final, esses dados devem ser recebidos 
novo_paciente = pd.DataFrame([[
    25, 1.75, 80, 2, 3, 2, 1, 1,
    'Male', 'yes', 'yes', 'Sometimes', 'no', 'no', 'Sometimes', 'Public_Transportation'
]], columns=[
    'Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE',
    'Gender', 'family_history_with_overweight', 'FAVC', 'CAEC', 'SMOKE', 'SCC', 'CALC', 'MTRANS'
])

# Normalizar o novo paciente
# Carregar o normalizador salvo durante o treinamento
normalizador = pickle.load(open('normalizador_obesity.pkl', 'rb'))

# Normalizar apenas as colunas numéricas
cols_num = metadata['colunas_numericas']
novo_paciente_num = normalizador.transform(novo_paciente[cols_num])
novo_paciente_num = pd.DataFrame(novo_paciente_num, columns=cols_num)

# Aplicar one-hot encoding nas colunas categóricas
cols_cat = metadata['colunas_categoricas']
novo_paciente_cat = pd.get_dummies(novo_paciente[cols_cat], prefix_sep='_', dtype=int)

# Juntar numéricas e categóricas normalizadas
novo_paciente_norm = novo_paciente_num.join(novo_paciente_cat, how='left')

# Alinhar colunas com o modelo e preencher valores faltantes com 0
paciente_normalizado_final = novo_paciente_norm.reindex(columns=todas_colunas, fill_value=0)

# Inferir o cluster ao qual o paciente pertence
# Carregar o modelo de clusters 
cluster_obesity = pickle.load(open('cluster_obesity.pkl', 'rb'))
cluster_paciente = cluster_obesity.predict(paciente_normalizado_final)
print('Cluster do novo paciente: ', cluster_paciente)