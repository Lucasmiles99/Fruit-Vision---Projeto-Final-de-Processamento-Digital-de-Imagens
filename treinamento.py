import cv2
import numpy as np
import joblib
import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from processamento import segmentar_frutas, localizar_frutas
from medidas import extrair_caracteristicas

RAIZ = Path(__file__).resolve().parent

DATASETS = RAIZ / "datasets" / "versao3"
MODELOS = RAIZ / "modelos"
RESULTADOS = RAIZ / "resultados"

CATEGORIAS = ["laranja", "tangerina"]
EXTENSOES = {".jpg", ".jpeg", ".png"}

def carregar_dataset(conjunto):
    caracteristicas = []
    rotulos = []
    ignoradas = []

    print(f"\nCarregando conjunto: {conjunto}")

    for categoria in CATEGORIAS:
        pasta = DATASETS / conjunto / categoria
        quantidade = 0

        if not pasta.is_dir():
            raise FileNotFoundError(pasta)

        for arquivo in sorted(pasta.iterdir()):

            if arquivo.suffix.lower() not in EXTENSOES:
                continue

            dados = np.fromfile(str(arquivo), dtype=np.uint8)

            imagem = cv2.imdecode(
                dados,
                cv2.IMREAD_COLOR
            )

            if imagem is None:
                ignoradas.append(str(arquivo))
                continue

            mascara = segmentar_frutas(imagem)
            contornos = localizar_frutas(mascara)

            if not contornos:
                ignoradas.append(str(arquivo))
                continue

            contorno = max(
                contornos,
                key=cv2.contourArea
            )

            medidas = extrair_caracteristicas(
                imagem,
                contorno
            )

            caracteristicas.append(medidas)
            rotulos.append(categoria)

            quantidade += 1

        print(f"{categoria}: {quantidade} imagens processadas")

        if quantidade == 0:
            raise ValueError(
                f"Nenhuma imagem válida em {pasta}"
            )

    print(f"Imagens ignoradas: {len(ignoradas)}")

    X = np.array(caracteristicas)
    y = np.array(rotulos)

    if X.shape[1] != 16 or not np.all(np.isfinite(X)):
        raise ValueError("Características inválidas.")

    return X, y, ignoradas

def avaliar_modelo(modelo, X, y, conjunto):
    previsoes = modelo.predict(X)

    acuracia = accuracy_score(y, previsoes)

    relatorio = classification_report(
        y,
        previsoes,
        labels=CATEGORIAS,
        zero_division=0,
        output_dict=True
    )

    matriz = confusion_matrix(
        y,
        previsoes,
        labels=CATEGORIAS
    )

    print("\n" + "=" * 50)
    print(f"RESULTADOS - {conjunto.upper()}")
    print("=" * 50)

    print(f"Acurácia: {acuracia * 100:.2f}%")

    print(classification_report(
        y,
        previsoes,
        labels=CATEGORIAS,
        zero_division=0
    ))

    print("Matriz de confusão:")
    print(matriz)

    figura, eixo = plt.subplots(figsize=(6, 5))

    exibicao = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=CATEGORIAS
    )

    exibicao.plot(
        ax=eixo,
        cmap="Blues",
        colorbar=False
    )

    eixo.set_title(
        f"Matriz de Confusão - {conjunto}"
    )

    eixo.set_xlabel("Classe prevista")
    eixo.set_ylabel("Classe real")

    figura.tight_layout()

    figura.savefig(
        RESULTADOS / f"matriz_{conjunto}.png",
        dpi=150
    )

    plt.close(figura)

    return {
        "quantidade": len(y),
        "acuracia": float(acuracia),
        "matriz_confusao": matriz.tolist(),
        "relatorio": relatorio
    }

def treinar_modelo():
    MODELOS.mkdir(exist_ok=True)
    RESULTADOS.mkdir(exist_ok=True)

    print("=" * 50)
    print("FRUIT VISION - RANDOM FOREST - VERSÃO 3")
    print("=" * 50)

    X_train, y_train, erros_train = carregar_dataset(
        "treinamento"
    )

    X_val, y_val, erros_val = carregar_dataset(
        "validacao"
    )

    X_test, y_test, erros_test = carregar_dataset(
        "teste"
    )

    modelo = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    print("\nIniciando treinamento...")

    inicio = perf_counter()

    modelo.fit(X_train, y_train)

    tempo = perf_counter() - inicio

    print("Treinamento concluído!")
    print(f"Tempo de treinamento: {tempo:.4f} segundos")

    validacao = avaliar_modelo(
        modelo,
        X_val,
        y_val,
        "validacao"
    )

    teste = avaliar_modelo(
        modelo,
        X_test,
        y_test,
        "teste"
    )

    caminho_modelo = MODELOS / "random_forest.joblib"

    joblib.dump(modelo, caminho_modelo)

    resultados = {
        "versao": 3,
        "class_weight": "balanced",
        "algoritmo": "Random Forest",
        "numero_arvores": 100,
        "numero_caracteristicas": X_train.shape[1],
        "imagens_treinamento": len(y_train),
        "imagens_validacao": len(y_val),
        "imagens_teste": len(y_test),
        "total_imagens_processadas": (
            len(y_train) + len(y_val) + len(y_test)
        ),
        "tempo_treinamento": tempo,
        "validacao": validacao,
        "teste": teste,
        "imagens_ignoradas": {
            "treinamento": erros_train,
            "validacao": erros_val,
            "teste": erros_test
        }
    }

    with open(
        RESULTADOS / "metricas.json",
        "w",
        encoding="utf-8"
    ) as arquivo:

        json.dump(
            resultados,
            arquivo,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 50)
    print("RESUMO DO TREINAMENTO")
    print("=" * 50)

    print("Imagens de treinamento:", len(y_train))
    print("Imagens de validação:", len(y_val))
    print("Imagens de teste:", len(y_test))

    total = len(y_train) + len(y_val) + len(y_test)

    ignoradas = (
        len(erros_train)
        + len(erros_val)
        + len(erros_test)
    )

    print("Total de imagens processadas:", total)
    print("Total de imagens ignoradas:", ignoradas)

    print("\nModelo salvo em:", caminho_modelo)
    print("Métricas e gráficos salvos em resultados.")
    print("Treinamento finalizado com sucesso!")
    print("=" * 50)

if __name__ == "__main__":
    treinar_modelo()