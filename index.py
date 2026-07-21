import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)


#configuration
MODEL_PATH = "model/best_model.pkl"
OUT_DIR = "model"
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams["figure.autolayout"] = True


#chargement
df = pd.read_csv(
    "raw/heart_disease_risk_2026.csv",
    encoding="utf-8"
)
target = "has_heart_disease"




#nettoyage
bool_cols = df.select_dtypes(include="bool").columns
df[bool_cols] = df[bool_cols].astype(int)


#analyse des données
numeric_cols = df.select_dtypes(include=[np.number]).columns.drop(target)
if 'patient_id' in numeric_cols:
    numeric_cols = numeric_cols.drop('patient_id')


#distribution cible
fig, ax = plt.subplots(figsize=(5, 4))
df[target].value_counts().plot(kind="bar", color=["#1f77b4", "#ff7f0e"], ax=ax)
ax.set_title("Repartition : malade vs sain")
ax.set_xticklabels(["Sain (0)", "Malade (1)"], rotation=0)
fig.savefig(f"{OUT_DIR}/target_distribution.png", dpi=150)
plt.close(fig)


#corrélation
correlations = df[numeric_cols.tolist() + [target]].corr()[target].drop(target)
top_10_vars = correlations.abs().sort_values(ascending=False).head(10).index.tolist()




#
# variables = [
#     "age",
#     "cholesterol",
#     "blood_pressure",
#     "bmi",
#     "smoking"
# ]
#

# corr_top = correlations[correlations.index.isin(variables)].sort_values()

corr_top = correlations[top_10_vars].sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
corr_top.plot(kind="barh", color=np.where(corr_top > 0, "#B4362B", "#2B5F5A"), ax=ax)
ax.set_title("Top 10 : Corrélation avec has_heart_disease")
fig.savefig(f"{OUT_DIR}/correlation_with_target.png", dpi=150)
plt.close(fig)



#heatmap
cols_to_plot = top_10_vars + [target]
fig, ax = plt.subplots(figsize=(9, 7))


sns.heatmap(df[cols_to_plot].corr(), cmap="RdBu_r", center=0, annot=True, fmt=".2f", ax=ax)
ax.set_title("Matrice de corrélation (Top 10 variables)")
fig.savefig(f"{OUT_DIR}/correlation_heatmap.png", dpi=150)
plt.close(fig)





#préparation
X = df.drop(columns=[target])
y = df[target]

#encodage
X = pd.get_dummies(
    X,
    drop_first=True
)



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



#standardisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)




#entraînement
models = {
    "RandomForest":
        RandomForestClassifier(
            random_state=42
        ),

    "LogisticRegression":
        LogisticRegression(
            max_iter=1000
        )

}



results = {}
for name, model in models.items():

    print("\n--------------------")
    print(name)
    print("--------------------")


    if name == "LogisticRegression":

        model.fit(
            X_train_scaled,
            y_train
        )

        y_pred = model.predict(
            X_test_scaled
        )

        y_proba = model.predict_proba(
            X_test_scaled
        )[:,1]


    else:

        model.fit(
            X_train,
            y_train
        )

        y_pred = model.predict(
            X_test
        )

        y_proba = model.predict_proba(
            X_test
        )[:,1]



    acc = accuracy_score(
        y_test,
        y_pred
    )


    fpr, tpr, _ = roc_curve(
        y_test,
        y_proba
    )


    results[name] = {

        "model": model,
        "accuracy": acc,
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc(fpr,tpr),
        "prediction": y_pred

    }


    print(
        "Accuracy:",
        round(acc,4)
    )

    print(
        classification_report(
            y_test,
            y_pred
        )
    )





#choix modèle
best_name = max(
    results,
    key=lambda x: results[x]["accuracy"]
)


best_model = results[best_name]["model"]


print(
    "\nMeilleur modèle :",
    best_name
)




# Courbe ROC

fig, ax = plt.subplots(figsize=(6,6))
for name,r in results.items():
    ax.plot(
        r["fpr"],
        r["tpr"],
        label=f"{name} AUC={r['auc']:.3f}"
    )


ax.plot(
    [0,1],
    [0,1],
    "--",
    color="grey"
)


ax.set_xlabel(
    "Faux positifs"
)

ax.set_ylabel(
    "Vrais positifs"
)

ax.set_title(
    "Comparaison ROC"
)

ax.legend()


fig.savefig(
    f"{OUT_DIR}/roc_comparison.png",
    dpi=150
)

plt.close(fig)




#matrice confusion
fig, ax = plt.subplots(figsize=(5,5))


ConfusionMatrixDisplay(
    confusion_matrix(
        y_test,
        results[best_name]["prediction"]
    ),
    display_labels=[
        "Sain",
        "Malade"
    ]
).plot(
    ax=ax,
    cmap="Greens",
    colorbar=False
)

ax.set_title(
    f"matrice confusion - {best_name}"
)
fig.savefig(
    f"{OUT_DIR}/confusion_matrix_best.png",
    dpi=150
)

plt.close(fig)





#importance variables

if best_name == "RandomForest":
    importance = pd.DataFrame({
        "Variable": X.columns,
        "Importance":
            best_model.feature_importances_
    })


    importance = (
        importance
        .sort_values(
            "Importance",
            ascending=False
        )
        .head(12)
    )


    fig, ax = plt.subplots(figsize=(8,6))


    ax.barh(
        importance["Variable"],
        importance["Importance"]
    )


    ax.set_title(
        "Importance des variables"
    )

    fig.savefig(
        f"{OUT_DIR}/feature_importance.png",
        dpi=150
    )

    plt.close(fig)





#sauvegarde modèle



joblib.dump(

    {

        "model": best_model,

        "model_name": best_name,

        "scaler": scaler,

        "columns": X.columns.tolist()

    },

    MODEL_PATH

)



print(
    f"\nModèle sauvegardé dans {MODEL_PATH}"
)





#chargement modèle
def charger_modele():

    data = joblib.load(
        MODEL_PATH
    )

    return (
        data["model"],
        data["scaler"],
        data["columns"],
        data["model_name"]
    )






#prédiction
def predire_maladie_cardiaque(patient_data):
    model, scaler, columns, model_name = charger_modele()

    X_patient = pd.DataFrame(
        [patient_data]
    )

    X_patient = pd.get_dummies(
        X_patient,
        drop_first=True
    )

    for col in columns:

        if col not in X_patient.columns:

            X_patient[col] = 0


    X_patient = X_patient[columns]

    if model_name == "LogisticRegression":

        X_patient = scaler.transform(
            X_patient
        )



    prediction = model.predict(
        X_patient
    )[0]


    probabilite = model.predict_proba(
        X_patient
    )[0][1]



    return prediction, probabilite





#affichage
def afficher_prediction(patient_data):

    prediction, probabilite = predire_maladie_cardiaque(
        patient_data
    )

    print("\n---------- resultat ----------")


    if prediction -- 1:

        print(
            "prediction : Maladie cardiaque"
        )

    else:
        print(
            "prediction : Patient sain"
        )

    print(
        f"Probabilité : {probabilite*100:.2f}%"
    )



    if probabilite >= 0.70:
        print(
            "Niveau de risque : Élevé"
        )

    elif probabilite >= 0.50:
        print(
            "Niveau de risque : Modéré"
        )


    else:

        print(
            "Niveau de risque : Faible"
        )



    return prediction, probabilite




patient = {
    "age": 55,
    "gender": 1,
    "cholesterol": 240,
    "blood_pressure": 150,
    "smoking": 1
}

afficher_prediction(patient)