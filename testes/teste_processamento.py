import cv2
import numpy as np
from pathlib import Path

from processamento import segmentar_frutas, localizar_frutas

def testar_processamento():
    imagem = np.full((300, 400, 3), 255, dtype=np.uint8)

    cv2.circle(imagem, (100, 150), 55, (0, 140, 255), -1)
    cv2.circle(imagem, (280, 150), 45, (0, 100, 240), -1)

    mascara = segmentar_frutas(imagem)
    frutas = localizar_frutas(mascara)

    resultado = imagem.copy()

    for contorno in frutas:
        x, y, largura, altura = cv2.boundingRect(contorno)

        cv2.rectangle(
            resultado,
            (x, y),
            (x + largura, y + altura),
            (0, 180, 0),
            2
        )

    pasta = Path("resultados")
    pasta.mkdir(exist_ok=True)

    cv2.imwrite(str(pasta / "teste_original.png"), imagem)
    cv2.imwrite(str(pasta / "teste_mascara.png"), mascara)
    cv2.imwrite(str(pasta / "teste_contornos.png"), resultado)

    print("Regiões detectadas:", len(frutas))

    assert mascara.shape == (300, 400)
    assert len(frutas) == 2

    print("Segmentação HSV: OK")
    print("Operações morfológicas: OK")
    print("Detecção de contornos: OK")
    print("Imagens salvas na pasta resultados.")
    print("\nTeste concluído com sucesso!")

if __name__ == "__main__":
    testar_processamento()