import cv2
import joblib

from pathlib import Path

from processamento import segmentar_frutas, localizar_frutas
from medidas import extrair_caracteristicas

RAIZ = Path(__file__).resolve().parent
CAMINHO_MODELO = RAIZ / "modelos" / "random_forest.joblib"

class DetectorFrutas:

    def __init__(self, confianca_minima=0.70):
        self.modelo = joblib.load(CAMINHO_MODELO)
        self.confianca_minima = confianca_minima

    def detectar(self, imagem):
        mascara = segmentar_frutas(imagem)
        contornos = localizar_frutas(mascara)

        deteccoes = []

        for contorno in contornos:
            caracteristicas = extrair_caracteristicas(
                imagem, contorno
            )

            probabilidades = self.modelo.predict_proba(
                [caracteristicas]
            )[0]

            indice = probabilidades.argmax()

            categoria = str(self.modelo.classes_[indice])
            confianca = float(probabilidades[indice])

            if confianca < self.confianca_minima:
                categoria = "indefinida"

            x, y, largura, altura = cv2.boundingRect(contorno)

            deteccoes.append({
                "categoria": categoria,
                "confianca": confianca,
                "x": x,
                "y": y,
                "largura": largura,
                "altura": altura
            })

        return deteccoes, mascara