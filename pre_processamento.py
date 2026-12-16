import argparse
from pathlib import Path

import cv2
import numpy as np

from brilho import ajustar_brilho, luminosidade_media
from histograma import gerar_histograma

RAIZ = Path(__file__).resolve().parent

def carregar_imagem(caminho):
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f'Imagem não encontrada: {caminho}')
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    if dados.size == 0:
        raise ValueError('Arquivo de imagem vazio.')
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError(f'Não foi possível carregar: {caminho}')
    return imagem

def salvar_imagem(caminho, imagem):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    sucesso, dados = cv2.imencode('.png', imagem)
    if not sucesso:
        raise ValueError('Não foi possível salvar a imagem.')
    dados.tofile(str(caminho))

def pre_processar(imagem, brilho=0, filtro='gaussiano'):
    resultado = ajustar_brilho(imagem, brilho) if brilho else imagem.copy()
    if filtro == 'gaussiano':
        return cv2.GaussianBlur(resultado, (5, 5), 0)
    if filtro == 'mediana':
        return cv2.medianBlur(resultado, 5)
    if filtro == 'bilateral':
        return cv2.bilateralFilter(resultado, 9, 75, 75)
    if filtro == 'nenhum':
        return resultado
    raise ValueError('Filtro desconhecido.')

def executar(caminho, brilho=0, filtro='gaussiano'):
    caminho = Path(caminho)
    imagem = carregar_imagem(caminho)
    resultado = pre_processar(imagem, brilho, filtro)
    pasta = RAIZ / 'resultados' / 'pre_processamento' / caminho.stem
    salvar_imagem(pasta / 'original.png', imagem)
    salvar_imagem(pasta / 'processada.png', resultado)
    salvar_imagem(pasta / 'cinza.png', cv2.cvtColor(resultado, cv2.COLOR_BGR2GRAY))
    hsv = cv2.cvtColor(resultado, cv2.COLOR_BGR2HSV)
    for indice, nome in enumerate(('tonalidade', 'saturacao', 'valor')):
        salvar_imagem(pasta / f'hsv_{nome}.png', hsv[:, :, indice])
    gerar_histograma(imagem, pasta / 'histograma_original.png')
    gerar_histograma(resultado, pasta / 'histograma_processado.png')
    print('FRUIT VISION - PRÉ-PROCESSAMENTO EXPERIMENTAL')
    print('Filtro:', filtro)
    print('Ajuste de brilho:', brilho)
    print(f'Luminosidade original: {luminosidade_media(imagem):.2f}')
    print(f'Luminosidade processada: {luminosidade_media(resultado):.2f}')
    print('Resultados salvos em:', pasta)

def main():
    parser = argparse.ArgumentParser(description='Pré-processamento experimental')
    parser.add_argument('imagem')
    parser.add_argument('--brilho', type=int, default=0, choices=range(-255, 256), metavar='-255 a 255')
    parser.add_argument('--filtro', choices=['gaussiano', 'mediana', 'bilateral', 'nenhum'], default='gaussiano')
    args = parser.parse_args()
    executar(args.imagem, args.brilho, args.filtro)

if __name__ == '__main__':
    main()