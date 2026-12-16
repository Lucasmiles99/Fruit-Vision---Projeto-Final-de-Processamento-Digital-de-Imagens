import numpy as np

from conversor import converter_rgb, converter_hsv, converter_cinza

def testar_conversor():
    imagem = np.zeros((100, 100, 3), dtype=np.uint8)
    imagem[:, :] = (0, 140, 255)

    rgb = converter_rgb(imagem)
    hsv = converter_hsv(imagem)
    cinza = converter_cinza(imagem)

    print("Imagem original:", imagem.shape)
    print("Imagem RGB:", rgb.shape)
    print("Imagem HSV:", hsv.shape)
    print("Imagem cinza:", cinza.shape)

    assert rgb[0, 0].tolist() == [255, 140, 0]
    assert hsv.shape == (100, 100, 3)
    assert cinza.shape == (100, 100)

    print("\nTeste do conversor concluido com sucesso!")

if __name__ == "__main__":
    testar_conversor()