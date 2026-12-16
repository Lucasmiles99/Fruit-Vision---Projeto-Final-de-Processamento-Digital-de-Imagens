from pathlib import Path
import random
import shutil

RAIZ = Path(__file__).resolve().parent
ORIGEM = RAIZ / "datasets" / "fruits360"
DESTINO = RAIZ / "datasets" / "versao3"

CATEGORIAS = {
    "Orange 1": "laranja",
    "Orange 2": "laranja",
    "Orange 3": "laranja",
    "orange 4": "laranja",
    "Orange 5": "laranja",
    "Mandarine 1": "tangerina"
}

EXTENSOES = {".jpg", ".jpeg", ".png"}

def listar_imagens(pasta):
    if not pasta.is_dir():
        raise FileNotFoundError(pasta)

    return sorted(
        arquivo for arquivo in pasta.iterdir()
        if arquivo.is_file()
        and arquivo.suffix.lower() in EXTENSOES
    )

def copiar_imagens(imagens, conjunto, categoria, origem):
    pasta = DESTINO / conjunto / categoria
    pasta.mkdir(parents=True, exist_ok=True)

    prefixo = origem.lower().replace(" ", "_")

    for imagem in imagens:
        nome = f"{prefixo}_{imagem.name}"
        shutil.copy2(imagem, pasta / nome)

    return len(imagens)

def preparar_dataset():
    random.seed(42)

    totais = {
        "treinamento": 0,
        "validacao": 0,
        "teste": 0
    }

    print("=" * 50)
    print("FRUIT VISION - DATASET VERSAO 3")
    print("=" * 50)

    for origem, categoria in CATEGORIAS.items():

        imagens_train = listar_imagens(
            ORIGEM / "Training" / origem
        )

        imagens_test = listar_imagens(
            ORIGEM / "Test" / origem
        )

        random.shuffle(imagens_train)

        limite = int(len(imagens_train) * 0.8)

        conjuntos = {
            "treinamento": imagens_train[:limite],
            "validacao": imagens_train[limite:],
            "teste": imagens_test
        }

        print(f"\nCategoria original: {origem}")
        print(f"Classificacao: {categoria}")

        for conjunto, imagens in conjuntos.items():
            quantidade = copiar_imagens(
                imagens,
                conjunto,
                categoria,
                origem
            )

            totais[conjunto] += quantidade

            print(f"{conjunto}: {quantidade} imagens")

    print("\n" + "=" * 50)

    for conjunto, quantidade in totais.items():
        print(f"{conjunto}: {quantidade} imagens")

    print(f"Total: {sum(totais.values())} imagens")
    print("Dataset da versao 3 preparado!")
    print("=" * 50)

if __name__ == "__main__":
    if DESTINO.exists():
        raise FileExistsError(
            "A pasta versao3 ja existe. "
            "Confira seu conteudo antes de continuar."
        )

    preparar_dataset()