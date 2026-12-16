import cv2

CORES = {
    "laranja": (0, 150, 255),
    "tangerina": (0, 180, 0),
    "indefinida": (0, 0, 255)
}

def contar_frutas(deteccoes):
    contagem = {
        "laranja": 0,
        "tangerina": 0,
        "indefinida": 0
    }

    for deteccao in deteccoes:
        categoria = deteccao["categoria"]
        contagem[categoria] += 1

    return contagem

def desenhar_deteccoes(imagem, deteccoes):
    resultado = imagem.copy()

    for deteccao in deteccoes:
        categoria = deteccao["categoria"]
        confianca = deteccao["confianca"]

        x = deteccao["x"]
        y = deteccao["y"]
        largura = deteccao["largura"]
        altura = deteccao["altura"]

        cor = CORES[categoria]

        cv2.rectangle(
            resultado,
            (x, y),
            (x + largura - 1, y + altura - 1),
            cor,
            2
        )

        texto = f"{categoria.capitalize()} {confianca:.0%}"

        cv2.putText(
            resultado,
            texto,
            (x, max(15, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            cor,
            2
        )

    return resultado