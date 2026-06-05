from pathlib import Path
import sys

import pandas as pd
from sklearn import svm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import questionary
except ImportError:
    questionary = None


ARQUIVO_CLEAN = "entregas_logisticas_clean.csv"
COLUNA_ALVO = "classe_risco_atraso"
CATEGORICAS_ORIGINAIS = ['tipo_carga', 'regiao', 'turno_saida', 'clima', 'veiculo', 'transito', 'status_documentacao']
CLASSES = {0: ('Baixo risco', 'Entrega dentro do planejamento usual.'), 1: ('Risco moderado', 'Monitorar rota e janelas de entrega.'), 2: ('Alto risco', 'Replanejar rota ou acionar contingencia.')}
EXEMPLOS_NUMERICOS = {'motorista_experiencia_anos': 4, 'distancia_km': 120, 'paradas_previstas': 4, 'volume_entregas': 18, 'idade_veiculo_anos': 5, 'prazo_horas': 10}
LIMITES_NUMERICOS = {'motorista_experiencia_anos': (0, 40), 'distancia_km': (1, 1200), 'paradas_previstas': (0, 30), 'volume_entregas': (1, 120), 'idade_veiculo_anos': (0, 30), 'prazo_horas': (1, 96)}


def terminal_com_cor() -> bool:
    return sys.stdout.isatty()


def cor(texto: str, codigo: str) -> str:
    if not terminal_com_cor():
        return texto
    return f"[{codigo}m{texto}[0m"


def titulo(texto: str) -> None:
    print("\n" + cor("=" * 72, "36"))
    print(cor(texto, "1;36"))
    print(cor("=" * 72, "36"))


def subtitulo(texto: str) -> None:
    print("\n" + cor(f"-- {texto} --", "1;34"))


def formatar_rotulo(valor: str) -> str:
    return valor.replace("_", " ").title()


def converter_numero(texto: str) -> float:
    return float(texto.replace(",", "."))


def obter_mensagem_limite(coluna: str) -> str:
    minimo, maximo = LIMITES_NUMERICOS[coluna]
    return f"Informe um valor entre {minimo} e {maximo}."


def validar_valor_numerico(coluna: str, valor: float) -> bool:
    minimo, maximo = LIMITES_NUMERICOS[coluna]
    return minimo <= valor <= maximo


def validar_numero(coluna: str, texto: str) -> bool | str:
    try:
        numero = converter_numero(texto)
    except ValueError:
        return "Digite um numero valido."

    if not validar_valor_numerico(coluna, numero):
        return obter_mensagem_limite(coluna)

    return True


def ler_valor_usuario(coluna: str) -> float:
    exemplo = EXEMPLOS_NUMERICOS.get(coluna, "")
    rotulo = f"{formatar_rotulo(coluna)} [{exemplo}]" if exemplo != "" else formatar_rotulo(coluna)

    if questionary is not None and sys.stdin.isatty():
        while True:
            resposta = questionary.text(rotulo + ":", validate=lambda texto: validar_numero(coluna, texto)).ask()
            if resposta is None:
                raise KeyboardInterrupt
            try:
                return converter_numero(resposta)
            except ValueError:
                print(cor("Digite um numero valido.", "31"))

    while True:
        valor = input(f"{rotulo}: ").strip()
        try:
            numero = converter_numero(valor)
        except ValueError:
            print(cor("Digite um numero valido.", "31"))
            continue

        if validar_valor_numerico(coluna, numero):
            return numero

        print(cor(obter_mensagem_limite(coluna), "31"))


def obter_opcoes_categoricas(colunas: list[str]) -> dict[str, list[str]]:
    opcoes: dict[str, list[str]] = {}

    for categorica in CATEGORICAS_ORIGINAIS:
        prefixo = f"{categorica}_"
        valores = sorted(coluna.removeprefix(prefixo) for coluna in colunas if coluna.startswith(prefixo))
        if valores:
            opcoes[categorica] = valores

    return opcoes


def ler_opcao_usuario(coluna: str, opcoes: list[str]) -> str:
    rotulo = formatar_rotulo(coluna)

    if questionary is not None and sys.stdin.isatty():
        escolhas = [questionary.Choice(title=f"{indice} - {formatar_rotulo(opcao)}", value=opcao) for indice, opcao in enumerate(opcoes, start=1)]
        resposta = questionary.select(rotulo, choices=escolhas, instruction="Use as setas e pressione Enter", qmark=">", pointer=">").ask()
        if resposta is None:
            raise KeyboardInterrupt
        return resposta

    print(f"\n{rotulo}:")
    for indice, opcao in enumerate(opcoes, start=1):
        print(f"{indice} - {formatar_rotulo(opcao)}")

    while True:
        valor = input("Escolha uma opcao pelo numero ou texto: ").strip()
        if valor.isdigit() and 1 <= int(valor) <= len(opcoes):
            return opcoes[int(valor) - 1]
        if valor in opcoes:
            return valor
        print(cor("Opcao invalida. Tente novamente.", "31"))


def ler_dados_usuario(colunas: list[str]) -> pd.DataFrame:
    opcoes_categoricas = obter_opcoes_categoricas(colunas)
    colunas_dummy = {f"{categorica}_{opcao}" for categorica, opcoes in opcoes_categoricas.items() for opcao in opcoes}
    colunas_numericas = [coluna for coluna in colunas if coluna not in colunas_dummy]
    dados_usuario = {coluna: 0.0 for coluna in colunas}

    subtitulo("Dados numericos")
    for coluna in colunas_numericas:
        dados_usuario[coluna] = ler_valor_usuario(coluna)

    subtitulo("Dados categoricos")
    for categorica in CATEGORICAS_ORIGINAIS:
        if categorica not in opcoes_categoricas:
            continue
        opcao = ler_opcao_usuario(categorica, opcoes_categoricas[categorica])
        dados_usuario[f"{categorica}_{opcao}"] = 1.0

    return pd.DataFrame([dados_usuario], columns=colunas)


def imprimir_resultado(predicao: object) -> None:
    classe_int = int(predicao)
    nome, mensagem = CLASSES.get(classe_int, ("Classe desconhecida", "Revise os dados informados."))
    titulo("Resultado da classificacao")
    print(cor(f"Classe {classe_int} - {nome}", "1;33"))
    print(mensagem)


def main() -> None:
    if not Path(ARQUIVO_CLEAN).exists():
        raise FileNotFoundError(f"Arquivo {ARQUIVO_CLEAN} nao encontrado. Execute limpeza.py primeiro.")

    titulo("Classificador de risco de atraso em entregas")
    df = pd.read_csv(ARQUIVO_CLEAN)
    X = df.drop(columns=[COLUNA_ALVO])
    y = df[COLUNA_ALVO]

    classificador = make_pipeline(StandardScaler(), svm.SVC(gamma="auto"))
    classificador.fit(X, y)

    titulo("Nova classificacao")
    novo_df = ler_dados_usuario(list(X.columns))
    predicao = classificador.predict(novo_df)[0]
    imprimir_resultado(predicao)


if __name__ == "__main__":
    main()
