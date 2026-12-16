import cv2
import numpy as np

from conversor import converter_hsv
from filtros import filtro_gaussiano

def segmentar_frutas(imagem):
    suavizada = filtro_gaussiano(imagem)
    hsv = converter_hsv(suavizada)

    limite_inferior = np.array([3, 65, 50], dtype=np.uint8)
    limite_superior = np.array([35, 255, 255], dtype=np.uint8)

    mascara = cv2.inRange(
        hsv,
        limite_inferior,
        limite_superior
    )

    elemento = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_OPEN,
        elemento
    )

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_CLOSE,
        elemento
    )

    return mascara

def localizar_frutas(mascara, area_minima=100):
    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    frutas = []

    for contorno in contornos:
        area = cv2.contourArea(contorno)

        if area >= area_minima:
            frutas.append(contorno)

    return frutas