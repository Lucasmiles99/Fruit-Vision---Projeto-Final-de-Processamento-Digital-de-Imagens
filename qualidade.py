import cv2
import numpy as np

from conversor import converter_hsv, converter_cinza

def calcular_percentual(mascara, regiao):
    total = np.count_nonzero(regiao)

    if total == 0:
        return 0.0

    quantidade = np.count_nonzero(
        cv2.bitwise_and(mascara, regiao)
    )

    return round(quantidade / total * 100, 2)

def analisar_qualidade(imagem, contorno):
    regiao = np.zeros(imagem.shape[:2], dtype=np.uint8)

    cv2.drawContours(
        regiao, [contorno], -1, 255, -1
    )

    hsv = converter_hsv(imagem)
    cinza = converter_cinza(imagem)

    verdes = cv2.inRange(
        hsv,
        np.array([35, 60, 50]),
        np.array([85, 255, 255])
    )

    alaranjados = cv2.inRange(
        hsv,
        np.array([3, 65, 80]),
        np.array([35, 255, 255])
    )

    escuros = cv2.inRange(
        hsv,
        np.array([0, 0, 0]),
        np.array([179, 255, 65])
    )

    marrons = cv2.inRange(
        hsv,
        np.array([3, 50, 66]),
        np.array([25, 255, 120])
    )

    percentual_verde = calcular_percentual(
        verdes, regiao
    )

    percentual_alaranjado = calcular_percentual(
        alaranjados, regiao
    )

    percentual_escuro = calcular_percentual(
        escuros, regiao
    )

    percentual_marrom = calcular_percentual(
        marrons, regiao
    )

    luminosidade = cv2.mean(
        hsv[:, :, 2], mask=regiao
    )[0]

    laplaciano = cv2.Laplacian(
        cinza, cv2.CV_64F
    )

    regiao_interna = cv2.erode(
        regiao,
        np.ones((5, 5), dtype=np.uint8)
    )

    pixels = laplaciano[regiao_interna > 0]

    textura = float(np.var(pixels)) if pixels.size else 0.0

    area = cv2.contourArea(contorno)
    perimetro = cv2.arcLength(contorno, True)

    circularidade = (
        4 * np.pi * area / perimetro ** 2
        if perimetro > 0 else 0.0
    )

    return {
        "verde": percentual_verde,
        "alaranjado": percentual_alaranjado,
        "escuro": percentual_escuro,
        "marrom": percentual_marrom,
        "luminosidade": round(luminosidade, 2),
        "textura": round(textura, 4),
        "circularidade": round(circularidade, 4)
    }

def comparar_frutas(fruta1, fruta2):
    diferencas = {}

    for caracteristica in fruta1:
        diferenca = (
            fruta2[caracteristica]
            - fruta1[caracteristica]
        )

        diferencas[caracteristica] = round(
            diferenca, 4
        )

    return diferencas