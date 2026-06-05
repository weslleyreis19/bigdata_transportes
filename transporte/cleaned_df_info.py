from pathlib import Path

import pandas as pd


CLEANED_DATA_PATH = "entregas_logisticas_clean.csv"

arquivo = Path(CLEANED_DATA_PATH)

if arquivo.is_file():
    df = pd.read_csv(arquivo)
    df.info(verbose=True, show_counts=True)
else:
    print(f"\nArquivo {arquivo} nao encontrado. Execute limpeza.py primeiro.\n")
