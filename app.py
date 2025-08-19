"""
Análise de Churn da Telecom X

Este script realiza uma análise completa de evasão de clientes, incluindo:
1. Carregamento e pré-processamento de dados de um arquivo JSON.
2. Análise exploratória dos dados para entender a proporção de churn e a correlação entre variáveis.
3. Visualização da relação entre tempo de contrato, gastos e a evasão.
4. Divisão dos dados em conjuntos de treino e teste.
5. Treinamento de dois modelos de machine learning: Regressão Logística (com normalização) e Random Forest.
6. Avaliação detalhada de cada modelo usando métricas como acurácia, precisão, recall e F1-score.
7. Análise da importância das variáveis para cada modelo, identificando os principais fatores de churn.
"""

# 1. Importação das bibliotecas necessárias
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np

# --- 2. Carregamento e Pré-processamento dos Dados ---

# Função para achatar a estrutura aninhada do JSON
def flatten_json(y):
    """
    Converte um dicionário aninhado em um dicionário de um único nível.
    """
    out = {}

    def flatten(x, name=''):
        if type(x) is dict:
            for a in x:
                flatten(x[a], name + a + '_')
        elif type(x) is list:
            i = 0
            for a in x:
                flatten(a, name + str(i) + '_')
                i += 1
        else:
            out[name[:-1]] = x

    flatten(y)
    return out

# Carregar os dados do arquivo JSON
try:
    with open('TelecomX_Data.json', 'r') as f:
        json_data = pd.read_json(f)
except FileNotFoundError:
    print("Erro: O arquivo 'TelecomX_Data.json' não foi encontrado.")
    print("Por favor, certifique-se de que o arquivo está no mesmo diretório que o script.")
    exit()


# Converter para dicionário, achatar e criar o DataFrame
records = json_data.to_dict('records')
flat_data = [flatten_json(record) for record in records]
df = pd.DataFrame(flat_data)

print("Dados carregados com sucesso. Dimensões do DataFrame:", df.shape)
print("\nPrimeiras 5 linhas do DataFrame:")
print(df.head())

# Limpeza e transformação dos dados
# Eliminar a coluna 'customerID' que não tem valor preditivo
df = df.drop(columns=['customerID'])

# Converter a coluna alvo 'Churn' para formato numérico (1 para 'Yes', 0 para 'No')
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

# A coluna 'account_Charges_Total' pode conter espaços em branco e precisa ser convertida para numérica.
# Erros de conversão (espaços em branco) serão substituídos pela mediana da coluna.
df['account_Charges_Total'] = pd.to_numeric(df['account_Charges_Total'], errors='coerce')
df['account_Charges_Total'].fillna(df['account_Charges_Total'].median(), inplace=True)

# Transformar variáveis categóricas em numéricas com one-hot encoding
df_encoded = pd.get_dummies(df, drop_first=True)
print("\nDimensões do DataFrame após o one-hot encoding:", df_encoded.shape)


# --- 3. Análise Exploratória e Visualização ---

print("\n--- Análise Exploratória dos Dados ---")

# Calcular e exibir a proporção de clientes que evadiram
churn_proportion = df['Churn'].value_counts(normalize=True) * 100
print(f"\nProporção de Churn:\n{churn_proportion}\n")

# Visualizar a matriz de correlação
plt.figure(figsize=(20, 15))
correlation_matrix = df_encoded.corr()
sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', fmt=".1f")
plt.title('Matriz de Correlação de Todas as Variáveis', fontsize=16)
plt.show()

# Visualizar a relação entre tempo de contrato e evasão
plt.figure(figsize=(10, 6))
sns.boxplot(x='Churn', y='customer_tenure', data=df)
plt.title('Tempo de Contrato vs. Evasão (Churn)', fontsize=14)
plt.xlabel('Evasão (0 = Não, 1 = Sim)', fontsize=12)
plt.ylabel('Tempo de Contrato (meses)', fontsize=12)
plt.show()

# Visualizar a relação entre gasto total e evasão
plt.figure(figsize=(10, 6))
sns.boxplot(x='Churn', y='account_Charges_Total', data=df)
plt.title('Gasto Total vs. Evasão (Churn)', fontsize=14)
plt.xlabel('Evasão (0 = Não, 1 = Sim)', fontsize=12)
plt.ylabel('Gasto Total', fontsize=12)
plt.show()


# --- 4. Divisão dos Dados em Treino e Teste ---

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# Divisão 70% para treino e 30% para teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

print("\n--- Divisão dos Dados ---")
print(f"Tamanho do conjunto de treino: {X_train.shape[0]} amostras")
print(f"Tamanho do conjunto de teste: {X_test.shape[0]} amostras")


# --- 5. Criação e Treinamento dos Modelos ---

print("\n--- Treinamento dos Modelos ---")

# Modelo 1: Regressão Logística (com normalização)
# A normalização é importante para modelos baseados em distância como a Regressão Logística
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, random_state=42, solver='liblinear')
log_reg.fit(X_train_scaled, y_train)
y_pred_log_reg = log_reg.predict(X_test_scaled)
print("Modelo de Regressão Logística treinado com sucesso.")

# Modelo 2: Random Forest (sem normalização)
# Modelos baseados em árvore não são sensíveis à escala das variáveis
random_forest = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
random_forest.fit(X_train, y_train)
y_pred_rf = random_forest.predict(X_test)
print("Modelo Random Forest treinado com sucesso.")


# --- 6. Avaliação dos Modelos ---

def evaluate_model(y_true, y_pred, model_name):
    """
    Calcula e exibe as métricas de avaliação e a matriz de confusão para um modelo.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n--- Métricas de Avaliação para o modelo: {model_name} ---")
    print(f"Acurácia: {accuracy:.4f}")
    print(f"Precisão: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    
    # Visualização da Matriz de Confusão
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Permaneceu', 'Evadiu'],
                yticklabels=['Permaneceu', 'Evadiu'])
    plt.title(f'Matriz de Confusão - {model_name}', fontsize=14)
    plt.ylabel('Classe Real', fontsize=12)
    plt.xlabel('Classe Prevista', fontsize=12)
    plt.show()

evaluate_model(y_test, y_pred_log_reg, "Regressão Logística")
evaluate_model(y_test, y_pred_rf, "Random Forest")


# --- 7. Análise das Variáveis Mais Relevantes ---

print("\n--- Análise de Importância das Variáveis ---")

# Para a Regressão Logística, analisamos os coeficientes
# O valor absoluto do coeficiente indica a força da influência da variável
coefficients = pd.DataFrame({
    'Variável': X.columns,
    'Coeficiente': log_reg.coef_[0]
})
coefficients['Coeficiente_Absoluto'] = np.abs(coefficients['Coeficiente'])
log_reg_importance = coefficients.sort_values('Coeficiente_Absoluto', ascending=False)

print("\nTop 10 Variáveis Mais Relevantes - Regressão Logística:")
print(log_reg_importance.head(10))


# Para o Random Forest, usamos o atributo 'feature_importances_'
feature_importance = pd.DataFrame({
    'Variável': X.columns,
    'Importância': random_forest.feature_importances_
})
rf_importance = feature_importance.sort_values('Importância', ascending=False)

print("\nTop 10 Variáveis Mais Relevantes - Random Forest:")
print(rf_importance.head(10))

# Visualização da importância das variáveis para o Random Forest
plt.figure(figsize=(12, 8))
sns.barplot(x='Importância', y='Variável', data=rf_importance.head(15), palette='viridis')
plt.title('Importância das Variáveis - Random Forest', fontsize=16)
plt.xlabel('Importância', fontsize=12)
plt.ylabel('Variável', fontsize=12)
plt.show()
