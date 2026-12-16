import cv2
import numpy as np

from pathlib import Path
from detector import DetectorFrutas
from pos_processamento import contar_frutas
from pos_processamento import desenhar_deteccoes
from main import carregar_imagem, salvar_imagem

RAIZ = Path(__file__).resolve().parent.parent
DATASET = RAIZ / "datasets" / "versao3" / "teste"
RESULTADOS = RAIZ / "resultados"

def obter_frutas(categoria, quantidade):
    pasta = DATASET / categoria

    arquivos = sorted(
        arquivo for arquivo in pasta.iterdir()
        if arquivo.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if len(arquivos) < quantidade:
        raise ValueError("Quantidade insuficiente de imagens.")

    return [
        carregar_imagem(arquivo)
        for arquivo in arquivos[:quantidade]
    ]

def criar_composicao(frutas):
    largura = len(frutas) * 140 + 40

    imagem = np.full(
        (180, largura, 3),
        255,
        dtype=np.uint8
    )

    for indice, fruta in enumerate(frutas):
        fruta = cv2.resize(fruta, (100, 100))

        x = 40 + indice * 140
        y = 40

        imagem[y:y + 100, x:x + 100] = fruta

    return imagem

def executar_teste(detector, nome, imagem, esperado):
    deteccoes, mascara = detector.detectar(imagem)

    contagem = contar_frutas(deteccoes)
    resultado = desenhar_deteccoes(imagem, deteccoes)

    salvar_imagem(
        RESULTADOS / f"{nome}_original.png",
        imagem
    )

    salvar_imagem(
        RESULTADOS / f"{nome}_mascara.png",
        mascara
    )

    salvar_imagem(
        RESULTADOS / f"{nome}_reconhecimento.png",
        resultado
    )

    print("\n" + "=" * 45)
    print("Teste:", nome)
    print("=" * 45)

    print("Laranjas esperadas:", esperado["laranja"])
    print("Laranjas detectadas:", contagem["laranja"])

    print("Tangerinas esperadas:", esperado["tangerina"])
    print("Tangerinas detectadas:", contagem["tangerina"])

    print("Indefinidas:", contagem["indefinida"])
    print("Total de regiões:", len(deteccoes))

    correto = contagem == esperado

    if correto:
        print("Resultado: CONTAGEM CORRETA")
    else:
        print("Resultado: DIVERGÊNCIA NA CONTAGEM")

    return correto

def testar_integracao():
    RESULTADOS.mkdir(exist_ok=True)

    detector = DetectorFrutas()

    laranjas = obter_frutas("laranja", 3)
    tangerinas = obter_frutas("tangerina", 3)

    testes = [
        (
            "integracao_laranjas",
            criar_composicao(laranjas),
            {"laranja": 3, "tangerina": 0, "indefinida": 0}
        ),
        (
            "integracao_tangerinas",
            criar_composicao(tangerinas),
            {"laranja": 0, "tangerina": 3, "indefinida": 0}
        ),
        (
            "integracao_misturadas",
            criar_composicao(laranjas[:2] + tangerinas[:2]),
            {"laranja": 2, "tangerina": 2, "indefinida": 0}
        ),
        (
            "integracao_sem_frutas",
            np.full((300, 400, 3), 255, dtype=np.uint8),
            {"laranja": 0, "tangerina": 0, "indefinida": 0}
        )
    ]

    acertos = 0

    for nome, imagem, esperado in testes:
        if executar_teste(detector, nome, imagem, esperado):
            acertos += 1

    print("\n" + "=" * 45)
    print("RESUMO DOS TESTES DE INTEGRAÇÃO")
    print("=" * 45)

    print("Testes realizados:", len(testes))
    print("Contagens corretas:", acertos)
    print("Contagens divergentes:", len(testes) - acertos)

    print("\nImagens salvas na pasta resultados.")

if __name__ == "__main__":
    testar_integracao()