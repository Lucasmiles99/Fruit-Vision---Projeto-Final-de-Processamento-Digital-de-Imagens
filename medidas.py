import cv2
import numpy as np

from conversor import converter_rgb
from conversor import converter_hsv
from conversor import converter_cinza

def padronizar_regiao(imagem, mascara, contorno, tamanho=100):
    x, y, largura, altura = cv2.boundingRect(contorno)

    recorte = imagem[y:y + altura, x:x + largura]
    mascara_recorte = mascara[y:y + altura, x:x + largura]

    escala = (tamanho - 10) / max(largura, altura)

    nova_largura = max(1, round(largura * escala))
    nova_altura = max(1, round(altura * escala))

    interpolacao = (
        cv2.INTER_AREA if escala < 1
        else cv2.INTER_LINEAR
    )

    recorte = cv2.resize(
        recorte,
        (nova_largura, nova_altura),
        interpolation=interpolacao
    )

    mascara_recorte = cv2.resize(
        mascara_recorte,
        (nova_largura, nova_altura),
        interpolation=cv2.INTER_NEAREST
    )

    imagem_padrao = np.full(
        (tamanho, tamanho, 3), 255, dtype=np.uint8
    )

    mascara_padrao = np.zeros(
        (tamanho, tamanho), dtype=np.uint8
    )

    inicio_x = (tamanho - nova_largura) // 2
    inicio_y = (tamanho - nova_altura) // 2

    regiao = imagem_padrao[
        inicio_y:inicio_y + nova_altura,
        inicio_x:inicio_x + nova_largura
    ]

    regiao[mascara_recorte > 0] = recorte[mascara_recorte > 0]

    mascara_padrao[
        inicio_y:inicio_y + nova_altura,
        inicio_x:inicio_x + nova_largura
    ] = mascara_recorte

    return imagem_padrao, mascara_padrao

def extrair_caracteristicas(imagem, contorno):
    mascara = np.zeros(imagem.shape[:2], dtype=np.uint8)

    cv2.drawContours(mascara, [contorno], -1, 255, -1)

    imagem, mascara = padronizar_regiao(
        imagem, mascara, contorno
    )

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contornos:
        raise ValueError("Região inválida após padronização.")

    contorno = max(contornos, key=cv2.contourArea)

    rgb = converter_rgb(imagem)
    hsv = converter_hsv(imagem)
    cinza = converter_cinza(imagem)

    media_rgb, desvio_rgb = cv2.meanStdDev(
        rgb, mask=mascara
    )

    media_hsv, desvio_hsv = cv2.meanStdDev(
        hsv, mask=mascara
    )

    area = cv2.contourArea(contorno)
    perimetro = cv2.arcLength(contorno, True)

    _, _, largura, altura = cv2.boundingRect(contorno)

    circularidade = (
        4 * np.pi * area / perimetro ** 2
        if perimetro > 0 else 0.0
    )

    proporcao = largura / altura if altura > 0 else 0.0

    casco = cv2.convexHull(contorno)
    area_casco = cv2.contourArea(casco)

    solidez = area / area_casco if area_casco > 0 else 0.0

    laplaciano = cv2.Laplacian(cinza, cv2.CV_64F)

    mascara_interna = cv2.erode(
        mascara,
        np.ones((5, 5), dtype=np.uint8)
    )

    pixels = laplaciano[mascara_interna > 0]

    textura = float(np.var(pixels)) if pixels.size else 0.0

    caracteristicas = np.concatenate([
        media_rgb.flatten(),
        desvio_rgb.flatten(),
        media_hsv.flatten(),
        desvio_hsv.flatten(),
        [circularidade, proporcao, solidez, textura]
    ])

    return caracteristicas