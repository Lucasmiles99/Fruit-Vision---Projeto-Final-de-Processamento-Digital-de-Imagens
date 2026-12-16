import numpy as np

from filtros import (
    filtro_gaussiano,
    filtro_mediana,
    filtro_bilateral
)

def testar_filtros():
    imagem = np.zeros((100, 100, 3), dtype=np.uint8)
    imagem[25:75, 25:75] = (0, 140, 255)

    gaussiano = filtro_gaussiano(imagem)
    mediana = filtro_mediana(imagem)
    bilateral = filtro_bilateral(imagem)

    assert gaussiano.shape == imagem.shape
    assert mediana.shape == imagem.shape
    assert bilateral.shape == imagem.shape

    assert not np.array_equal(imagem, gaussiano)

    print("Filtro Gaussiano: OK")
    print("Filtro Mediana: OK")
    print("Filtro Bilateral: OK")

    print("\nTeste dos filtros concluido com sucesso!")

if __name__ == "__main__":
    testar_filtros()