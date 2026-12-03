# PCS3838: Inteligência Artificial
## Trabalho Prático - Classificação de Textos

**Alunos:** Gabriel Pereira de Carvalho (NUSP: 11257668), Henrique Eduardo dos Santos de Souza (NUSP: 13679972) e Mateus Kosicov Perugini (NUSP: 11932081)


**Dataset escolhido**: [ToxiFrench](https://huggingface.co/datasets/AxelDlv00/ToxiFrench) usado para classificação binária de textos em francês com 0 = não tóxico e 1 = tóxico.

**Encoders escolhidos**: utilizando os filtros do Hugging Face, selecionamos os seguintes encoders de propósito geral (escolhemos modelos pequenos para reduzir a latência do cálculo dos embeddings).
1. [Solon Embeddings — Base 0.1](https://huggingface.co/OrdalieTech/Solon-embeddings-base-0.1) (0.3B parâmetros)
2. [french-document-embedding i](https://huggingface.co/dangvantuan/french-document-embedding) (0.3B parâmetros)
3. [CANINE-s (CANINE pre-trained with subword loss)](https://huggingface.co/google/canine-s) (0.1B parâmetros)

Assim como foi pedido, os três encoders permanecem congelados durante todo o código. Como o cálculo dos embeddings é um processo demorado que requer uma máquina com bastante recursos computacionais, nesse notebook nós já partimos dos arquivos **.parquet** com os embeddings pré-calculados para cada encoder.

Utilizamos esses dados para treinar/avaliar classificadores de *regressão logística* e *MLP* utilizando as classes **LogisticRegression** e **MLPClassifier** do pacote *scikit-learn*. Também utilizamos a técnica de validação cruzada k-fold com k=5 assim como pedido no enunciado.

## Setup

Antes de rodar o Jupyter Notebook, é importante criar um ambiente virtual *venv* Python que vamos utilizar como Python kernel para o Notebook:

```
python -m venv venv
```

Usando VSCode, é importante indicar esse kernel para rodar o notebook. Logo nas primeiras células, as dependências no arquivo *requirements.txt* são instaladas nesse venv para rodar o restante do código.
