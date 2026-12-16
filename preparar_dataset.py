from pathlib import Path
import random
import shutil

RAIZ = Path(__file__).resolve().parent
DATASETS = RAIZ / "datasets"
ORIGEM = DATASETS / "fruits360"

CATEGORIAS = {
    "Orange 1": "laranja",
    "Mandarine 1": "tangerina"
}

EXTENSOES = {".jpg", ".jpeg", ".png"}

def listar_imagens(pasta):
    if not pasta.is_dir():
        raise FileNotFoundError(f"Pasta não encontrada: {pasta}")

    return sorted(
        arquivo for arquivo in pasta.iterdir()
        if arquivo.is_file()
        and arquivo.suffix.lower() in EXTENSOES
    )

def copiar_imagens(imagens, destino):
    destino.mkdir(parents=True, exist_ok=True)

    for imagem in imagens:
        arquivo = destino / imagem.name

        if arquivo.exists():
            if arquivo.read_bytes() != imagem.read_bytes():
                raise FileExistsError(f"Arquivo diferente: {arquivo}")
        else:
            shutil.copy2(imagem, arquivo)

    return len(imagens)

def preparar_dataset():
    random.seed(42)
    total = 0

    print("=" * 50)
    print("FRUIT VISION - PREPARAÇÃO DO DATASET")
    print("=" * 50)

    for categoria_original, categoria in CATEGORIAS.items():
        imagens_train = listar_imagens(
            ORIGEM / "Training" / categoria_original
        )

        imagens_teste = listar_imagens(
            ORIGEM / "Test" / categoria_original
        )

        if len(imagens_train) < 2 or not imagens_teste:
            raise ValueError(f"Imagens insuficientes: {categoria}")

        random.shuffle(imagens_train)

        limite = int(len(imagens_train) * 0.8)

        treinamento = imagens_train[:limite]
        validacao = imagens_train[limite:]

        qtd_train = copiar_imagens(
            treinamento,
            DATASETS / "treinamento" / categoria
        )

        qtd_val = copiar_imagens(
            validacao,
            DATASETS / "validacao" / categoria
        )

        qtd_teste = copiar_imagens(
            imagens_teste,
            DATASETS / "teste" / categoria
        )

        subtotal = qtd_train + qtd_val + qtd_teste
        total += subtotal

        print(f"\nCategoria: {categoria.upper()}")
        print(f"Treinamento: {qtd_train} imagens")
        print(f"Validação:   {qtd_val} imagens")
        print(f"Teste:       {qtd_teste} imagens")
        print(f"Subtotal:    {subtotal} imagens")

    print("\n" + "=" * 50)
    print(f"Total: {total} imagens")
    print("Dataset preparado com sucesso!")
    print("=" * 50)

if __name__ == "__main__":
    preparar_dataset()