import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score 

# 1. Définir le nom de l'expérience dans MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("TP_MLFlow ")
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Définition des hyperparamètres à tester
nb_estimateurs = 10
profondeur_max = 3

mlflow.sklearn.autolog()
# Entraînement du modèle
mod = RandomForestClassifier(n_estimators=nb_estimateurs, max_depth=profondeur_max, random_state=42)
mod.fit(X_train, y_train)

# Calcul de la performance
y_pred = mod.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"Run terminé avec une accuracy de : {acc}") 
