import streamlit as st
import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

if "df" not in st.session_state:
    st.session_state.df = pd.read_csv("phones.csv")

df = st.session_state.df.copy()

st.title("Système de recommandation de téléphones (version web)")

st.subheader("Téléphones actuels")
st.dataframe(df)

st.subheader("Ajouter un nouveau téléphone")
with st.form("ajout_telephone"):
    nom = st.text_input("Nom du téléphone")
    prix = st.number_input("Prix ($)", min_value=0.0)
    ram = st.number_input("Mémoire RAM (Go)", min_value=0)
    stockage = st.number_input("Stockage (Go)", min_value=0)
    batterie = st.number_input("Batterie (mAh)", min_value=0)
    valider = st.form_submit_button("Ajouter")

    if valider:
        colonnes = ["name", "price", "ram", "storage", "battery"]
        nouveau_tel = pd.DataFrame([[nom, prix, ram, stockage, batterie]], columns=colonnes)

        df_sans_cluster = df.drop(columns=["cluster"], errors="ignore")
        df_sans_cluster = pd.concat([df_sans_cluster, nouveau_tel], ignore_index=True)

        df_sans_cluster.to_csv("phones.csv", index=False)
        st.session_state.df = df_sans_cluster
        st.success(f"Téléphone ajouté : {nom}")
        st.rerun()

features = ['price', 'ram', 'storage', 'battery']
if not all(col in df.columns for col in features):
    st.warning("Colonnes numériques manquantes. Veuillez ajouter des téléphones valides d’abord.")
    st.stop()

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.subheader("Matrice des distances (euclidienne)")
matrice_dist = squareform(pdist(X_scaled))
st.dataframe(pd.DataFrame(matrice_dist, index=df['name'], columns=df['name']))

st.subheader("Classification hiérarchique ascendante (CAH)")
Z = linkage(X_scaled, method='ward')

fig, ax = plt.subplots(figsize=(10, 5))
dendrogram(Z, labels=df['name'].to_list(), leaf_rotation=90)
plt.title("Dendrogramme (CAH)")
plt.xlabel("Téléphones")
plt.ylabel("Distance")
st.pyplot(fig)

distances = Z[:, 2]
diff = np.diff(distances[::-1])
k_optimal = np.argmax(diff) + 2
st.write(f"Nombre optimal de classes (k) : **{k_optimal}**")

kmeans = KMeans(n_clusters=k_optimal, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig2, ax2 = plt.subplots(figsize=(8, 5))
scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=df['cluster'], cmap='rainbow', s=80)

for i, nom in enumerate(df['name']):
    ax2.text(X_pca[i, 0] + 0.02, X_pca[i, 1] + 0.02, nom, fontsize=8)

plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.title("Regroupement des téléphones (K-Means + ACP)")
st.pyplot(fig2)

st.subheader("Afficher les téléphones du même groupe")
tel_selectionne = st.selectbox("Choisissez un téléphone :", df['name'])
id_cluster = df.loc[df['name'] == tel_selectionne, 'cluster'].values[0]
telephones_similaires = df[df['cluster'] == id_cluster].drop(columns=['cluster'])

st.info(f"Téléphones dans le même groupe que « {tel_selectionne} » :")
st.dataframe(telephones_similaires)
