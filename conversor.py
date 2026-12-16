import cv2

def converter_rgb(imagem):
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

def converter_hsv(imagem):
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)

def converter_cinza(imagem):
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)