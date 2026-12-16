# Fruit Vision

Sistema de Inteligência Artificial integrado ao Processamento
Digital de Imagens para reconhecimento de frutas cítricas.

## Autores

- Lucas Miles
- Daniel Machado

## Informações acadêmicas

- Instituição: Instituto Federal Catarinense - Campus Rio do Sul
- Curso: Bacharelado em Ciência da Computação
- Disciplina: Processamento Digital de Imagens
- Professor: André Alessandro Stein
- Semestre: 2026.2

## Objetivo

Desenvolver um sistema computacional capaz de localizar,
classificar e contabilizar frutas cítricas em imagens digitais,
utilizando técnicas de processamento de imagens e aprendizado
de máquina.

Inicialmente, o projeto contempla duas categorias:

- Laranja
- Tangerina

## Tecnologias

- Python
- OpenCV
- NumPy
- Matplotlib
- Pillow
- Scikit-learn
- Joblib

## Metodologia proposta

O desenvolvimento está dividido em três etapas:

1. Pré-processamento das imagens.
2. Segmentação e reconhecimento das frutas.
3. Pós-processamento e apresentação dos resultados.

O algoritmo Random Forest será utilizado na classificação
das características extraídas das imagens.

## Dataset

Fruits-360, disponibilizado por Mihai Oltean.

Repositório:
https://github.com/fruits-360/fruits-360-100x100

Licença: Creative Commons Attribution-ShareAlike 4.0.

https://creativecommons.org/licenses/by-sa/4.0/

O projeto utilizará um subconjunto das imagens originais,
organizado nas categorias laranja e tangerina.

## Distribuição do dataset

Após a preparação automática das imagens do Fruits-360,
foram organizadas 1.295 imagens em duas categorias.

| Categoria | Treinamento | Validação | Teste | Total |
|---|---:|---:|---:|---:|
| Laranja | 383 | 96 | 160 | 639 |
| Tangerina | 392 | 98 | 166 | 656 |
| Total | 775 | 194 | 326 | 1295 |

A preparação foi realizada pelo arquivo preparar_dataset.py,
preservando o conjunto de teste original do Fruits-360.

Para preparar o dataset, execute:

    python preparar_dataset.py

O conjunto original de treinamento foi dividido
aproximadamente em 80% para treinamento e 20% para
validação, utilizando a semente aleatória 42.

A avaliação também deverá considerar fotografias
independentes, devido à possibilidade de similaridade
entre as imagens da base original.

## Testes

Teste de conversão dos espaços de cores:

    python -m testes.teste_conversor

## Resultados preliminares

O teste de conversão entre BGR, RGB, HSV e escala de cinza
foi executado com sucesso, utilizando uma imagem sintética
de 100 x 100 pixels.

## Situação do projeto

Em desenvolvimento.

## Treinamento do modelo

O Fruit Vision utiliza o algoritmo Random Forest,
configurado com 100 árvores de decisão e semente
aleatória 42.

Cada região segmentada é representada por 16
características de cor, formato e textura.

Para executar o treinamento:

    python treinamento.py

O modelo treinado é armazenado em:

    modelos/random_forest.joblib

## Resultados do treinamento

Experimento realizado em 14/12/2026.

- Imagens de treinamento: 775
- Imagens de validação: 194
- Imagens de teste: 326
- Total de imagens processadas: 1295
- Imagens ignoradas: 0
- Acurácia na validação: 100%
- Acurácia no teste: 100%
- Tempo de treinamento: 0,3160 segundos

As métricas de precisão, recall e F1-Score
também atingiram 100% nas duas categorias.

## Limitações

Os resultados correspondem ao experimento realizado
com o subconjunto selecionado do Fruits-360.

A similaridade entre imagens da base pode favorecer
o desempenho do classificador.

A capacidade de reconhecimento em ambientes reais
deve ser avaliada com fotografias independentes.

## Resultados da versão 3

A terceira versão do Fruit Vision utilizou 5391 imagens
do Fruits-360, distribuídas entre cinco categorias
originais de laranjas e uma de tangerinas.

O Random Forest foi configurado com 100 árvores
de decisão e balanceamento por pesos de classes.

Resultados obtidos em 14/12/2026:

- Treinamento: 3234 imagens
- Validação: 811 imagens
- Teste: 1346 imagens
- Imagens processadas: 5391
- Imagens ignoradas: 0
- Acurácia na validação: 100%
- Acurácia no teste: 100%
- Tempo de treinamento: 0,4471 segundos

## Comparação experimental

| Indicador | V1 | V2 | V3 |
|---|---:|---:|---:|
| Dataset | 1295 | 1295 | 5391 |
| Acurácia na validação | 100% | 100% | 100% |
| Acurácia no teste | 100% | 100% | 100% |
| Acertos externos | 0/5 | 0/5 | 1/5 |
| Classificações indefinidas | 3 | 3 | 2 |
| Classificações incorretas | 2 | 2 | 2 |

A ampliação da base apresentou uma pequena melhoria
nas fotografias externas utilizadas para desenvolvimento.

Entretanto, a capacidade de generalização continua
sendo uma limitação do método implementado.

As métricas internas das versões não são diretamente
comparáveis, pois a composição do dataset foi ampliada.

## Testes de integração

Para executar os testes controlados de reconhecimento
e contagem de múltiplas frutas:

    python -m testes.teste_integracao

Os resultados visuais são armazenados na pasta resultados.