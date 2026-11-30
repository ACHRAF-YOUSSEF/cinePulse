import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="CinePulse-Miner", page_icon="🎬", layout="centered")

# Chargement des modèles et règles sauvegardés
@st.cache_resource
def load_artifacts():
    lr = joblib.load('models/modele_lineaire.pkl')
    log_reg = joblib.load('models/modele_logistique.pkl')
    scaler = joblib.load('models/scaler.pkl')
    mlb = joblib.load('models/mlb.pkl')
    apriori_data = joblib.load('models/apriori_data.pkl')
    return lr, log_reg, scaler, mlb, apriori_data

lr, log_reg, scaler, mlb, apriori_data = load_artifacts()
rules_df = apriori_data['rules']
budget_bins = apriori_data['budget_bins']
pop_bins = apriori_data['pop_bins']



st.title("🎬 CinePulse-Miner : Simulateur Box-Office")
st.markdown("Estimez les recettes mondiales, la rentabilité et les règles d'association d'un projet de film en pré-production.")

# Formulaire de saisie utilisateur
col1, col2 = st.columns(2)

with col1:
    budget = st.number_input(
        "Budget de production ($)",
        min_value=10000,
        max_value=400000000,
        value=45000000,
        step=1000000
    )
    runtime = st.slider("Durée prévue (minutes)", min_value=60, max_value=240, value=120)

with col2:
    popularity = st.slider(
        "Indice de Hype / Attente du public",
        min_value=1.0,
        max_value=150.0,
        value=50.0
    )
    available_genres = [g for g in mlb.classes_ if g != "Unknown"]
    genres = st.multiselect("Genres du film", available_genres, default=["Action", "Adventure"])

if st.button("🚀 Lancer la simulation", type="primary"):
    if not genres:
        st.warning("Veuillez sélectionner au moins un genre.")
    else:
        # 1. Prétraitement identique au notebook
        log_budget = np.log1p(budget)
        genres_enc = pd.DataFrame(mlb.transform([genres]), columns=mlb.classes_)
        df_num = pd.DataFrame([[log_budget, popularity, runtime]], columns=['log_budget', 'popularity', 'runtime'])
        X_input = pd.concat([df_num, genres_enc], axis=1)

        # 2. Normalisation et prédictions
        X_scaled = scaler.transform(X_input)
        rev_pred = np.expm1(lr.predict(X_scaled)[0])
        rentable_pred = log_reg.predict(X_scaled)[0]
        rentable_proba = log_reg.predict_proba(X_scaled)[0][1]

        # 3. Affichage des résultats prédictifs
        st.divider()
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.metric(label="💰 Recettes Mondiales Estimées", value=f"{rev_pred:,.0f} $")

        with res_col2:
            verdict = "SUCCÈS COMMERCIAL" if rentable_pred == 1 else "RISQUE D'ÉCHEC"
            st.metric(
                label="📊 Verdict Rentabilité (ROI > 2x)",
                value=verdict,
                delta=f"{rentable_proba:.1%} de probabilité"
            )

        # 4. Transformation des valeurs continues en classes Apriori exactes
        st.subheader("🔍 Règles d'Association (Apriori) correspondantes")
        
        budget_tag = pd.cut(
            [budget],
            bins=budget_bins,
            labels=['Budget_Low_Budget', 'Budget_Medium_Budget', 'Budget_High_Budget']
        )[0]
        
        pop_tag = pd.cut(
            [popularity],
            bins=pop_bins,
            labels=['Popularity_Low_Pop', 'Popularity_Medium_Pop', 'Popularity_High_Pop']
        )[0]

        user_items = set(genres + [str(budget_tag), str(pop_tag)])
        st.caption(f"Profil discrétisé : `{budget_tag}` | `{pop_tag}` | Genres : `{', '.join(genres)}`")

        matching_rules = rules_df[
            rules_df['antecedents'].apply(lambda ant: set(ant).issubset(user_items))
        ].sort_values(by='lift', ascending=False)

        if not matching_rules.empty:
            display_rules = matching_rules.copy()
            display_rules['Condition (Antécédents)'] = display_rules['antecedents'].apply(lambda x: ", ".join(x))
            display_rules['Résultat (Conséquents)'] = display_rules['consequents'].apply(lambda x: ", ".join(x))
            display_rules['Confiance'] = display_rules['confidence'].apply(lambda x: f"{x:.1%}")
            display_rules['Lift'] = display_rules['lift'].apply(lambda x: f"{x:.2f}")
            st.dataframe(
                display_rules[['Condition (Antécédents)', 'Résultat (Conséquents)', 'Confiance', 'Lift']],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Aucune règle Apriori fréquente ne correspond exactement à cette combinaison.")