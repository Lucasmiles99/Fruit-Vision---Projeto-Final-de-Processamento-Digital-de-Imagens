from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

def calcular_histograma(imagem, mascara=None):
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    canais = {'azul': imagem[:, :, 0], 'verde': imagem[:, :, 1],
              'vermelho': imagem[:, :, 2], 'cinza': cinza}
    return {nome: cv2.calcHist([canal], [0], mascara, [256], [0, 256]).ravel()
            for nome, canal in canais.items()}

def gerar_histograma(imagem, destino, mascara=None):
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    histogramas = calcular_histograma(imagem, mascara)
    cores = {'azul': 'blue', 'verde': 'green', 'vermelho': 'red', 'cinza': 'gray'}
    figura, eixos = plt.subplots(1, 2, figsize=(10, 4))
    for nome in ('azul', 'verde', 'vermelho'):
        eixos[0].plot(histogramas[nome], color=cores[nome], label=nome.capitalize())
    eixos[0].set_title('Histograma RGB')
    eixos[0].legend()
    eixos[1].plot(histogramas['cinza'], color='gray')
    eixos[1].set_title('Histograma em escala de cinza')
    for eixo in eixos:
        eixo.set_xlim(0, 255)
        eixo.set_xlabel('Intensidade')
        eixo.set_ylabel('Quantidade de pixels')
    figura.tight_layout()
    figura.savefig(destino, dpi=150)
    plt.close(figura)
    return destino

if __name__ == '__main__':
    imagem = np.full((100, 100, 3), 100, dtype=np.uint8)
    dados = calcular_histograma(imagem)
    assert all(h[100] == 10000 and h.sum() == 10000 for h in dados.values())
    print('Teste de histograma concluído com sucesso!')