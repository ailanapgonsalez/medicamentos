# -*- coding: utf-8 -*-
"""
Created on Wed Nov  5 12:50:57 2025

@author: Usuário
"""

# ==============================================
# Similaridade de cosseno entre antidepressivos
# ==============================================

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. Carregar o dataset ---
# Caso já tenha salvo o CSV:
# df = pd.read_csv("dataset_efeitos_antidepressivos.csv")

# Se quiser gerar novamente no próprio código:
dados = {
    "Medicamento": [
        "Fluoxetina", "Sertralina", "Paroxetina", "Citalopram", "Escitalopram",
        "Venlafaxina", "Duloxetina", "Bupropiona", "Mirtazapina", "Amitriptilina"
    ],
    "Classe_Farmacológica": [
        "ISRS", "ISRS", "ISRS", "ISRS", "ISRS",
        "IRSN", "IRSN", "NDRI", "NaSSA", "Tricíclico"
    ],
    "Efeito_Colateral": [
        "Náusea", "Insônia", "Disfunção sexual", "Boca seca", "Tontura",
        "Sudorese excessiva", "Ansiedade", "Insônia", "Ganho de peso", "Sonolência"
    ],
    "Gravidade": [
        "Leve", "Moderado", "Moderado", "Leve", "Leve",
        "Moderado", "Moderado", "Moderado", "Leve", "Leve"
    ],
    "Frequência": [
        "Comum", "Comum", "Comum", "Comum", "Comum",
        "Comum", "Comum", "Comum", "Muito Comum", "Muito Comum"
    ]
}

df = pd.DataFrame(dados)

# --- 2. Criar representação textual por medicamento ---
df["Texto"] = (
    df["Classe_Farmacológica"] + " " +
    df["Efeito_Colateral"] + " " +
    df["Gravidade"] + " " +
    df["Frequência"]
)

# --- 3. Aplicar TF-IDF ---
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["Texto"])

# --- 4. Calcular similaridade do cosseno ---
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# --- 5. Mostrar os medicamentos mais semelhantes à Fluoxetina ---
medicamento_alvo = "Fluoxetina"
idx = df[df["Medicamento"] == medicamento_alvo].index[0]

# Obter pontuações de similaridade
similaridades = list(enumerate(cosine_sim[idx]))

# Ordenar por maior similaridade (exceto o próprio)
similaridades = sorted(similaridades, key=lambda x: x[1], reverse=True)[1:6]

print(f"Medicamentos mais semelhantes a {medicamento_alvo}:\n")
for i, score in similaridades:
    print(f"{df.iloc[i]['Medicamento']}: {score:.3f}")
    
    # ==============================================
# Similaridade de cosseno entre antidepressivos
# ==============================================

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. Carregar o dataset ---
# Caso já tenha salvo o CSV:
# df = pd.read_csv("dataset_efeitos_antidepressivos.csv")


  

    