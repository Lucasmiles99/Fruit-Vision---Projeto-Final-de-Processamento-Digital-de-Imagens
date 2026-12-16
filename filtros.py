import cv2

def filtro_gaussiano(imagem, tamanho=5):
    return cv2.GaussianBlur(imagem, (tamanho, tamanho), 0)

def filtro_mediana(imagem, tamanho=5):
    return cv2.medianBlur(imagem, tamanho)

def filtro_bilateral(imagem):
    return cv2.bilateralFilter(imagem, 9, 75, 75)