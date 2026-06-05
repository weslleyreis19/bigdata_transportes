from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from sklearn import svm, tree
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ARQUIVO_CLEAN = "entregas_logisticas_clean.csv"
COLUNA_ALVO = "classe_risco_atraso"


def calcular_acuracia(y_verdadeiro: Iterable[object], y_predito: Iterable[object]) -> float:
    return float(accuracy_score(y_verdadeiro, y_predito))


def avaliar_modelos(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=[COLUNA_ALVO])
    y = df[COLUNA_ALVO]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

    modelos = {
        "Arvore de Decisao": tree.DecisionTreeClassifier(max_depth=5, min_samples_leaf=12, random_state=1),
        "SVM": svm.SVC(),
        "SVM com StandardScaler": make_pipeline(StandardScaler(), svm.SVC(gamma="auto")),
    }
    resultados = {}

    for nome, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        resultados[nome] = calcular_acuracia(y_test, y_pred)

    return resultados


def imprimir_resultados_modelos(resultados: dict[str, float]) -> None:
    print("\nComparacao dos classificadores")
    print("-" * 32)

    for nome, acuracia in resultados.items():
        print(f"{nome:<24} {acuracia:.4f}")


def main() -> None:
    if not Path(ARQUIVO_CLEAN).exists():
        raise FileNotFoundError(f"Arquivo {ARQUIVO_CLEAN} nao encontrado. Execute limpeza.py primeiro.")

    df = pd.read_csv(ARQUIVO_CLEAN)
    resultados = avaliar_modelos(df)
    imprimir_resultados_modelos(resultados)


if __name__ == "__main__":
    main()
