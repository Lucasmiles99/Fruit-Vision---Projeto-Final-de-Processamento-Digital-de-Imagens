import cv2
import numpy as np

from qualidade import analisar_qualidade
from qualidade import comparar_frutas

def testar_qualidade():
    fruta1 = np.full(
        (200, 200, 3), 255, dtype=np.uint8
    )

    cv2.circle(
        fruta1,
        (100, 100),
        65,
        (0, 140, 255),
        -1
    )

    fruta2 = fruta1.copy()

    cv2.circle(fruta2, (80, 90), 15, (15, 25, 45), -1)
    cv2.circle(fruta2, (120, 115), 12, (20, 45, 70), -1)
    cv2.circle(fruta2, (90, 135), 8, (10, 20, 35), -1)

    mascara = np.zeros(
        (200, 200), dtype=np.uint8
    )

    cv2.circle(mascara, (100, 100), 65, 255, -1)

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contorno = max(
        contornos,
        key=cv2.contourArea
    )

    qualidade1 = analisar_qualidade(
        fruta1, contorno
    )

    qualidade2 = analisar_qualidade(
        fruta2, contorno
    )

    diferencas = comparar_frutas(
        qualidade1, qualidade2
    )

    print("=" * 45)
    print("FRUIT VISION - ANALISE DE QUALIDADE")
    print("=" * 45)

    print("\nFRUTA 1 - Sem manchas simuladas")

    for nome, valor in qualidade1.items():
        print(f"{nome}: {valor}")

    print("\nFRUTA 2 - Com manchas simuladas")

    for nome, valor in qualidade2.items():
        print(f"{nome}: {valor}")

    print("\nCOMPARACAO ENTRE AS FRUTAS")

    for nome, valor in diferencas.items():
        print(f"{nome}: {valor:+.4f}")

    assert qualidade2["escuro"] > qualidade1["escuro"]

    print("\nTeste de qualidade concluido com sucesso!")

if __name__ == "__main__":
    testar_qualidade()