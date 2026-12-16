import cv2
import numpy as np

from processamento import segmentar_frutas
from processamento import localizar_frutas
from medidas import extrair_caracteristicas

def testar_medidas():
    imagem = np.full((200, 200, 3), 255, dtype=np.uint8)

    cv2.circle(imagem, (100, 100), 60, (0, 140, 255), -1)

    mascara = segmentar_frutas(imagem)
    frutas = localizar_frutas(mascara)

    assert len(frutas) == 1

    caracteristicas = extrair_caracteristicas(
        imagem,
        frutas[0]
    )

    print("Regiões identificadas:", len(frutas))
    print("Quantidade de características:", len(caracteristicas))

    print("\nCircularidade:", round(caracteristicas[12], 4))
    print("Proporção:", round(caracteristicas[13], 4))
    print("Solidez:", round(caracteristicas[14], 4))
    print("Textura:", round(caracteristicas[15], 4))

    assert len(caracteristicas) == 16
    assert np.all(np.isfinite(caracteristicas))
    assert 0.8 < caracteristicas[12] <= 1.0

    print("\nTeste de medidas concluído com sucesso!")

if __name__ == "__main__":
    testar_medidas()