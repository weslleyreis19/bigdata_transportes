from pathlib import Path

import pandas as pd
from sklearn import tree


ARQUIVO_CLEAN = "entregas_logisticas_clean.csv"
ARQUIVO_SAIDA = "arvore_decisao.png"
ARQUIVO_REGRAS = "regras_arvore_decisao.txt"
COLUNA_ALVO = "classe_risco_atraso"
PROFUNDIDADE_MAXIMA = 4
MINIMO_AMOSTRAS_FOLHA = 20
NOMES_CLASSES = ['Baixo risco', 'Risco moderado', 'Alto risco']


def carregar_dados() -> tuple[pd.DataFrame, pd.Series]:
    if not Path(ARQUIVO_CLEAN).exists():
        raise FileNotFoundError(f"Arquivo {ARQUIVO_CLEAN} nao encontrado. Execute limpeza.py primeiro.")

    df = pd.read_csv(ARQUIVO_CLEAN)
    X = df.drop(columns=[COLUNA_ALVO])
    y = df[COLUNA_ALVO]
    return X, y


def treinar_arvore_decisao(X: pd.DataFrame, y: pd.Series) -> tree.DecisionTreeClassifier:
    classificador = tree.DecisionTreeClassifier(
        max_depth=PROFUNDIDADE_MAXIMA,
        min_samples_leaf=MINIMO_AMOSTRAS_FOLHA,
        random_state=1,
    )
    classificador.fit(X, y)
    return classificador


def salvar_imagem_arvore(classificador: tree.DecisionTreeClassifier, colunas: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib nao instalado. Instale as dependencias do requirements.txt.") from exc

    plt.figure(figsize=(24, 12))
    tree.plot_tree(
        classificador,
        feature_names=colunas,
        class_names=NOMES_CLASSES,
        filled=True,
        rounded=True,
        proportion=True,
        impurity=False,
        fontsize=7,
    )
    plt.tight_layout()
    plt.savefig(ARQUIVO_SAIDA, dpi=200)
    plt.close()


def salvar_regras_arvore(classificador: tree.DecisionTreeClassifier, colunas: list[str]) -> None:
    regras = tree.export_text(classificador, feature_names=colunas, max_depth=PROFUNDIDADE_MAXIMA)
    Path(ARQUIVO_REGRAS).write_text(regras, encoding="utf-8")


def main() -> None:
    X, y = carregar_dados()
    classificador = treinar_arvore_decisao(X, y)
    salvar_imagem_arvore(classificador, list(X.columns))
    print(f"Imagem da arvore salva como {ARQUIVO_SAIDA}")


if __name__ == "__main__":
    main()
