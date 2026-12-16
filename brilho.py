import cv2
import numpy as np

def ajustar_brilho(imagem, valor=0):
    """Ajusta a intensidade V no espaço HSV, preservando H e S."""
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
    intensidade = hsv[:, :, 2].astype(np.float32) + valor
    hsv[:, :, 2] = np.clip(intensidade, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def corrigir_gamma(imagem, gamma=1.0):
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('Gamma deve ser positivo e finito.')
    tabela = np.clip(255 * (np.arange(256) / 255) ** gamma, 0, 255)
    return cv2.LUT(imagem, np.rint(tabela).astype(np.uint8))

def luminosidade_media(imagem, mascara=None):
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
    return float(cv2.mean(hsv[:, :, 2], mask=mascara)[0])

if __name__ == '__main__':
    imagem = np.full((100, 100, 3), 100, dtype=np.uint8)
    assert luminosidade_media(ajustar_brilho(imagem, 30)) == 130
    assert luminosidade_media(ajustar_brilho(imagem, -150)) == 0
    assert np.array_equal(corrigir_gamma(imagem, 1), imagem)
    print('Teste de brilho concluído com sucesso!')