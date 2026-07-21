# Prédiction du risque de maladie cardiaque

Ce projet utilise le machine learning pour prédire si une personne risque d'avoir une maladie cardiaque, à partir de ses données de santé (âge, cholestérol, tension artérielle, etc.).

## Contenu du projet

```
raw/
  heart_disease_risk_2026.csv   → données des patients (8973 lignes)
model/
  best_model.pkl                 → modèle entraîné, prêt à l'emploi
  target_distribution.png        → répartition patients sains / malades
  correlation_with_target.png    → variables les plus liées à la maladie
  correlation_heatmap.png        → matrice de corrélation
  roc_comparison.png             → comparaison des modèles (courbe ROC)
  confusion_matrix_best.png      → résultats du meilleur modèle
index.py                         → script principal (analyse + entraînement + prédiction)
```

## Fonctionnement

Le script `index.py` effectue quatre étapes :

1. **Analyse des données** : il étudie les liens entre chaque variable (âge, tabac, cholestérol...) et la maladie cardiaque, et crée des graphiques pour les visualiser.
2. **Entraînement** : deux modèles sont testés, une Random Forest et une régression logistique. Le script garde automatiquement le plus performant.
3. **Évaluation** : la précision, la courbe ROC et la matrice de confusion permettent de vérifier la qualité du modèle choisi.
4. **Prédiction** : une fonction permet d'estimer, pour un nouveau patient, le risque de maladie cardiaque (faible, modéré ou élevé).

## Installation

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

## Utilisation

Lancer l'entraînement complet :

```bash
python index.py
```

Pour prédire le risque d'un patient, modifier les valeurs dans le script :

```python
patient = {
    "age": 55,
    "gender": 1,
    "cholesterol": 240,
    "blood_pressure": 150,
    "smoking": 1
}
```

Le résultat affiche la prédiction (malade ou sain), la probabilité, et le niveau de risque.

## Remarque

⚠️ Le script contient une petite erreur à corriger avant utilisation : à la ligne `if prediction -- 1:`, il faut écrire `if prediction == 1:` (l'opérateur de comparaison est mal écrit).
