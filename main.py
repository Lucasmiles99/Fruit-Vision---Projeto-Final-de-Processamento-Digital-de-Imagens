import cv2
import numpy as np
import argparse

from pathlib import Path
from time import perf_counter

from detector import DetectorFrutas
from pos_processamento import contar_frutas
from pos_processamento import desenhar_deteccoes
from comparador import executar_comparacao

RAIZ = Path(__file__).resolve().parent
RESULTADOS = RAIZ / "resultados"

def carregar_imagem(caminho):
    caminho = Path(caminho)

    if not caminho.is_file():
        raise FileNotFoundError(
            f"Imagem não encontrada: {caminho}"
        )

    dados = np.fromfile(str(caminho), dtype=np.uint8)

    imagem = cv2.imdecode(
        dados, cv2.IMREAD_COLOR
    )

    if imagem is None:
        raise ValueError(
            "Não foi possível carregar a imagem."
        )

    return imagem

def salvar_imagem(caminho, imagem):
    sucesso, dados = cv2.imencode(".png", imagem)

    if not sucesso:
        raise ValueError("Erro ao salvar a imagem.")

    dados.tofile(str(caminho))

def executar(caminho):
    RESULTADOS.mkdir(exist_ok=True)

    caminho = Path(caminho)

    imagem = carregar_imagem(caminho)
    detector = DetectorFrutas()

    inicio = perf_counter()

    deteccoes, mascara = detector.detectar(imagem)

    resultado = desenhar_deteccoes(
        imagem, deteccoes
    )

    contagem = contar_frutas(deteccoes)

    tempo = perf_counter() - inicio

    nome = caminho.stem

    salvar_imagem(
        RESULTADOS / f"{nome}_reconhecimento.png",
        resultado
    )

    salvar_imagem(
        RESULTADOS / f"{nome}_mascara.png",
        mascara
    )

    print("=" * 50)
    print("FRUIT VISION - RECONHECIMENTO DE FRUTAS")
    print("=" * 50)

    print(f"\nImagem: {caminho.name}")

    for indice, deteccao in enumerate(
        deteccoes, start=1
    ):

        categoria = deteccao["categoria"]
        confianca = deteccao["confianca"]

        print(
            f"Região {indice}: "
            f"{categoria} - {confianca:.2%}"
        )

    print("\nCONTAGEM")
    print("Laranjas:", contagem["laranja"])
    print("Tangerinas:", contagem["tangerina"])
    print("Indefinidas:", contagem["indefinida"])
    print("Total de regiões:", len(deteccoes))

    print(
        f"\nTempo de processamento: "
        f"{tempo:.4f} segundos"
    )

    print("Imagens salvas na pasta resultados.")
    print("=" * 50)

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fruit Vision - Reconhecimento e "
            "comparação visual de frutas cítricas"
        )
    )

    parser.add_argument(
        "imagem",
        nargs="?",
        help="Imagem para reconhecimento"
    )

    parser.add_argument(
        "--comparar",
        nargs=2,
        metavar=("FRUTA_A", "FRUTA_B"),
        help="Comparar duas fotografias de frutas"
    )

    argumentos = parser.parse_args()

    if argumentos.imagem and argumentos.comparar:
        parser.error(
            "Escolha reconhecimento ou comparação."
        )

    try:

        if argumentos.comparar:
            fruta1, fruta2 = argumentos.comparar

            executar_comparacao(
                Path(fruta1),
                Path(fruta2)
            )

        elif argumentos.imagem:
            executar(Path(argumentos.imagem))

        else:
            parser.print_help()

    except (FileNotFoundError, ValueError) as erro:
        parser.exit(1, f"Erro: {erro}\n")

if __name__ == "__main__":
    main()