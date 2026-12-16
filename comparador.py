import cv2
import numpy as np
import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from qualidade import analisar_qualidade, comparar_frutas
from medidas import padronizar_regiao

RAIZ = Path(__file__).resolve().parent
DESTINO = RAIZ / "resultados" / "comparacoes"

def carregar_fruta(caminho):
    caminho = Path(caminho)

    if not caminho.is_file():
        raise FileNotFoundError(
            f"Imagem não encontrada: {caminho}"
        )

    dados = np.fromfile(str(caminho), dtype=np.uint8)

    if dados.size == 0:
        raise ValueError("Arquivo de imagem vazio.")

    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)

    if imagem is None:
        raise ValueError(f"Imagem inválida: {caminho}")

    return imagem

def segmentar_qualidade(imagem):

    suavizada = cv2.GaussianBlur(imagem, (5, 5), 0)

    hsv = cv2.cvtColor(
        suavizada, cv2.COLOR_BGR2HSV
    )

    saturacao = hsv[:, :, 1]
    luminosidade = hsv[:, :, 2]

    mascara = np.where(
        (saturacao > 45) | (luminosidade < 160),
        255,
        0
    ).astype(np.uint8)

    elemento_abertura = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_OPEN,
        elemento_abertura
    )

    altura, largura = imagem.shape[:2]

    tamanho = max(
        5,
        min(31, int(min(altura, largura) * 0.015))
    )

    if tamanho % 2 == 0:
        tamanho += 1

    elemento_fechamento = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (tamanho, tamanho)
    )

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_CLOSE,
        elemento_fechamento
    )

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contornos:
        raise ValueError(
            "Nenhuma região encontrada."
        )

    contorno = max(
        contornos,
        key=cv2.contourArea
    )

    area_original = cv2.contourArea(contorno)
    area_imagem = altura * largura

    if area_original <= 0:
        raise ValueError("Região inválida.")

    proporcao = area_original / area_imagem

    if proporcao < 0.01 or proporcao > 0.90:
        raise ValueError(
            "Segmentação inadequada. Utilize uma "
            "fotografia com fundo branco e uma "
            "fruta bem enquadrada."
        )

    casco = cv2.convexHull(contorno)
    area_casco = cv2.contourArea(casco)

    expansao = area_casco / area_original

    if (
        1.0 <= expansao <= 2.0
        and area_casco / area_imagem <= 0.90
    ):
        contorno = casco

    mascara_final = np.zeros(
        imagem.shape[:2],
        dtype=np.uint8
    )

    cv2.drawContours(
        mascara_final,
        [contorno],
        -1,
        255,
        -1
    )

    return mascara_final, contorno

def avaliar_fruta(caminho):

    imagem = carregar_fruta(caminho)

    mascara, contorno = segmentar_qualidade(
        imagem
    )

    imagem_padrao, mascara_padrao = padronizar_regiao(
        imagem,
        mascara,
        contorno
    )

    contornos, _ = cv2.findContours(
        mascara_padrao,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contornos:
        raise ValueError(
            "Região inválida após padronização."
        )

    contorno_padrao = max(
        contornos,
        key=cv2.contourArea
    )

    indicadores = analisar_qualidade(
        imagem_padrao,
        contorno_padrao
    )

    return imagem, mascara, indicadores

def gerar_grafico(fruta1, fruta2, destino):

    categorias = [
        "Verde",
        "Alaranjado",
        "Escuro",
        "Marrom"
    ]

    chaves = [
        "verde",
        "alaranjado",
        "escuro",
        "marrom"
    ]

    valores1 = [
        fruta1[chave] for chave in chaves
    ]

    valores2 = [
        fruta2[chave] for chave in chaves
    ]

    x = np.arange(len(categorias))
    largura = 0.35

    figura, eixo = plt.subplots(figsize=(9, 5))

    barras1 = eixo.bar(
        x - largura / 2,
        valores1,
        largura,
        label="Fruta A",
        color="steelblue"
    )

    barras2 = eixo.bar(
        x + largura / 2,
        valores2,
        largura,
        label="Fruta B",
        color="darkorange"
    )

    eixo.set_ylabel("Percentual de pixels (%)")
    eixo.set_title("Fruit Vision - Comparação visual")

    eixo.set_xticks(x)
    eixo.set_xticklabels(categorias)
    eixo.set_ylim(0, 115)

    eixo.legend()

    eixo.bar_label(barras1, fmt="%.1f")
    eixo.bar_label(barras2, fmt="%.1f")

    figura.tight_layout()
    figura.savefig(destino, dpi=150)

    plt.close(figura)

def salvar_mascara(caminho, mascara):

    sucesso, dados = cv2.imencode(
        ".png", mascara
    )

    if not sucesso:
        raise ValueError(
            "Erro ao salvar a máscara."
        )

    dados.tofile(str(caminho))

def executar_comparacao(caminho1, caminho2):

    DESTINO.mkdir(
        parents=True,
        exist_ok=True
    )

    caminho1 = Path(caminho1)
    caminho2 = Path(caminho2)

    imagem1, mascara1, fruta1 = avaliar_fruta(
        caminho1
    )

    imagem2, mascara2, fruta2 = avaliar_fruta(
        caminho2
    )

    diferencas = comparar_frutas(
        fruta1, fruta2
    )

    nome = f"{caminho1.stem}_vs_{caminho2.stem}"

    pasta = DESTINO / nome
    pasta.mkdir(exist_ok=True)

    salvar_mascara(
        pasta / "fruta_a_mascara.png",
        mascara1
    )

    salvar_mascara(
        pasta / "fruta_b_mascara.png",
        mascara2
    )

    gerar_grafico(
        fruta1,
        fruta2,
        pasta / "grafico_comparativo.png"
    )

    relatorio = {
        "fruta_a": caminho1.name,
        "fruta_b": caminho2.name,
        "indicadores_fruta_a": fruta1,
        "indicadores_fruta_b": fruta2,
        "diferencas_b_menos_a": diferencas,
        "segmentacao": (
            "HSV, operações morfológicas e "
            "reconstrução condicional por casco convexo."
        ),
        "observacao": (
            "Indicadores visuais experimentais. "
            "Não determinam maturação interna "
            "ou segurança para consumo. "
            "Os intervalos de cor podem se sobrepor."
        )
    }

    with open(
        pasta / "comparacao.json",
        "w",
        encoding="utf-8"
    ) as arquivo:

        json.dump(
            relatorio,
            arquivo,
            ensure_ascii=False,
            indent=4
        )

    print("=" * 65)
    print("FRUIT VISION - COMPARAÇÃO VISUAL")
    print("=" * 65)

    print(f"Fruta A: {caminho1.name}")
    print(f"Fruta B: {caminho2.name}")

    print()

    print(
        f"{'Característica':<20}"
        f"{'Fruta A':>12}"
        f"{'Fruta B':>12}"
        f"{'Diferença':>14}"
    )

    print("-" * 65)

    for chave in fruta1:

        print(
            f"{chave.capitalize():<20}"
            f"{fruta1[chave]:>12.4f}"
            f"{fruta2[chave]:>12.4f}"
            f"{diferencas[chave]:>+14.4f}"
        )

    print("\nDiferença calculada: Fruta B - Fruta A")

    print(
        "\nA análise apresenta diferenças visuais, "
        "não um diagnóstico de deterioração."
    )

    print("\nResultados salvos em:", pasta)
    print("Comparação concluída com sucesso!")
    print("=" * 65)

    return relatorio