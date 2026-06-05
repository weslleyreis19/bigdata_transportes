from pathlib import Path
import re
import unicodedata

import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype


ARQUIVO_RAW = "entregas_logisticas_raw.csv"
ARQUIVO_CLEAN = "entregas_logisticas_clean.csv"
COLUNA_ALVO = "classe_risco_atraso"
COLUNAS_REMOVIDAS = ['id', 'risco_atraso']

SUBSTITUICOES_CONHECIDAS = {
    "nao": "nao",
    "n": "nao",
    "sim": "sim",
    "s": "sim",
    "medio": "medio",
    "atencao": "atencao",
}


def encontrar_csv_raw() -> Path:
    caminhos = [Path(ARQUIVO_RAW), Path("data") / ARQUIVO_RAW]

    for caminho in caminhos:
        if caminho.exists():
            return caminho

    raise FileNotFoundError(f"Arquivo {ARQUIVO_RAW} nao encontrado.")


def remover_acentos(texto: str) -> str:
    texto_normalizado = unicodedata.normalize("NFKD", texto)
    return "".join(caractere for caractere in texto_normalizado if not unicodedata.combining(caractere))


def normalizar_texto(valor: object) -> object:
    if pd.isna(valor):
        return valor

    texto = str(valor).strip().lower()
    texto = remover_acentos(texto)
    texto = re.sub(r"\s+", " ", texto)

    if texto in SUBSTITUICOES_CONHECIDAS:
        return SUBSTITUICOES_CONHECIDAS[texto]

    texto = re.sub(r"[^a-z0-9]+", "_", texto)
    texto = re.sub(r"_+", "_", texto)
    return texto.strip("_")


def limpar_nome_coluna(coluna: object) -> str:
    nome = str(coluna).strip().lower()
    nome = remover_acentos(nome)
    nome = re.sub(r"[^a-z0-9]+", "_", nome)
    nome = re.sub(r"_+", "_", nome)
    return nome.strip("_")


def obter_colunas_texto(df: pd.DataFrame) -> list[str]:
    return [
        coluna
        for coluna in df.columns
        if is_object_dtype(df[coluna].dtype) or is_string_dtype(df[coluna].dtype)
    ]


def normalizar_colunas_categoricas(df: pd.DataFrame) -> pd.DataFrame:
    df_normalizado = df.copy()

    for coluna in obter_colunas_texto(df_normalizado):
        if coluna != COLUNA_ALVO:
            df_normalizado[coluna] = df_normalizado[coluna].map(normalizar_texto)

    return df_normalizado


def preencher_numericos_ausentes(df: pd.DataFrame) -> pd.DataFrame:
    df_preenchido = df.copy()

    for coluna in df_preenchido.columns:
        if coluna == COLUNA_ALVO:
            continue

        coluna_textual = is_object_dtype(df_preenchido[coluna].dtype) or is_string_dtype(df_preenchido[coluna].dtype)
        if not coluna_textual:
            df_preenchido[coluna] = df_preenchido[coluna].fillna(df_preenchido[coluna].median())

    return df_preenchido


def limpar_nome_colunas(df: pd.DataFrame) -> pd.DataFrame:
    df_limpo = df.copy()
    df_limpo.columns = [limpar_nome_coluna(coluna) for coluna in df_limpo.columns]

    if df_limpo.columns.duplicated().any():
        df_limpo = df_limpo.T.groupby(level=0, sort=False).max().T

    return df_limpo


def preprocessar_dados(df: pd.DataFrame) -> pd.DataFrame:
    df_processado = df.drop(columns=[coluna for coluna in COLUNAS_REMOVIDAS if coluna in df.columns])
    df_processado = normalizar_colunas_categoricas(df_processado)
    df_processado = preencher_numericos_ausentes(df_processado)
    df_processado = df_processado.dropna()

    colunas_categoricas = [
        coluna
        for coluna in obter_colunas_texto(df_processado)
        if coluna != COLUNA_ALVO
    ]
    df_processado = pd.get_dummies(df_processado, columns=colunas_categoricas, dtype=int)
    return limpar_nome_colunas(df_processado)


def main() -> None:
    caminho_raw = encontrar_csv_raw()
    df = pd.read_csv(caminho_raw)

    print("Info antes da limpeza:")
    df.info()

    df = preprocessar_dados(df)
    df.to_csv(ARQUIVO_CLEAN, index=False)
    print(f"\nArquivo salvo como {ARQUIVO_CLEAN}")


if __name__ == "__main__":
    main()
