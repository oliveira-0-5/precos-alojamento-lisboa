# Previsão de preços de alojamento local em Lisboa

Modelo que estima o **preço por noite** de um alojamento no concelho de Lisboa a partir das suas características e localização. Dá um **intervalo de preço**, e não só um número, e uma **explicação** dos fatores que mais pesam.

> Estimativa baseada em preços anunciados no Inside Airbnb. Não é aconselhamento comercial.

**Estado:** em desenvolvimento (etapa 4 de 8 concluída: validação).

## Dados

Fonte: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Lisboa, com licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Os dados não são versionados no Git. Descarrega-os para uma pasta com a data do snapshot:

```
data/raw/AAAA-MM-DD/listings.csv.gz
data/raw/AAAA-MM-DD/neighbourhoods.geojson
```

- **Âmbito:** só o concelho de Lisboa. O ficheiro original pode incluir outros concelhos, onde a distância ao centro não tem o mesmo significado.
- **Dados pessoais:** nomes, fotografias, textos de apresentação e perfis dos anfitriões são removidos na ingestão.

### O que é o "preço"

É o **preço anunciado, não o preço efetivamente pago**. Neste snapshot (recolhido entre 19 e 22 de setembro de 2026), cada preço é uma **cotação para uma estadia concreta**, com datas e número de noites próprios de cada anúncio.

- **Impostos:** só 11 % das cotações os discriminam. São retirados, para os preços serem comparáveis.
- **Hóspedes:** o imposto corresponde quase sempre à taxa turística de uma pessoa (4 € por noite). Tudo indica que a cotação é para 1 hóspede, sem suplementos por hóspede extra.
- **Taxa de limpeza:** quase nunca vem discriminada, por isso não é possível saber se está incluída.

### Limpeza

| Filtro | Anúncios | Porquê |
|---|---|---|
| Ficheiro original | 25 020 | |
| Concelho de Lisboa | 17 153 | Âmbito do projeto |
| Cotação de preço completa | 15 036 | Sem preço não há alvo |
| Encontrado nesta recolha | 14 699 | Os restantes foram copiados de uma recolha anterior |
| Cotação até 27 noites | 14 025 | A partir de 28 noites o preço é mensal |
| Review nos últimos 12 meses | 11 716 | Exclui anúncios inativos ou sem procura comprovada |
| Até 1 000 € por hóspede | 11 708 | 8 anúncios do mesmo anfitrião, com preços de bloqueio |

### Leakage

| Coluna | Problema |
|---|---|
| `estimated_revenue_l365d` | É o preço × ocupação estimada (confirmado em 100 % dos casos) |
| Valores de `price_quote_*`, descontos e impostos | São o próprio preço ou partes dele |
| `estimated_occupancy_l365d`, `availability_*` | Resultam da procura, que depende do preço |
| `review_scores_value` | Avalia a relação qualidade/preço |

A análise completa está em [01_eda.ipynb](notebooks/01_eda.ipynb).

![Preço por freguesia](reports/figures/03_preco_freguesia.png)

## Features

| Grupo | Features |
|---|---|
| Alojamento | Capacidade, quartos, camas, casas de banho (e se é partilhada), tipo de quarto, tipo de propriedade em 7 grupos, estadia mínima |
| Comodidades | Número total e 15 variáveis binárias (ar condicionado, elevador, vista, piscina, estacionamento…) |
| Localização | Freguesia, coordenadas, distância à Praça do Comércio |
| Reputação | Número de reviews, avaliação geral, limpeza e localização |
| Anfitrião | Número de anúncios, anos de atividade, superhost |
| Cotação | Noites, proporção de noites de sexta e sábado, antecedência |
| Vizinhança | Nível de preço dos 20 anúncios mais próximos, calculado *out-of-fold* |

**O risco do preço dos vizinhos.** Se a média incluir o próprio anúncio, a resposta entra nas features. Retirar só o próprio também não chega, porque cada anfitrião tende a dar preços parecidos aos seus anúncios. Por isso, cada valor é calculado sem nenhum anúncio do mesmo anfitrião.

![Leakage no preço dos vizinhos](reports/figures/08_leakage_vizinhos.png)

Detalhes em [02_features.ipynb](notebooks/02_features.ipynb).

## Validação

O mesmo modelo parece melhor ou pior consoante a forma como os dados são divididos:

| Validação | MAE | Erro mediano | R² (log) |
|---|---|---|---|
| Aleatória | 33,7 € | 14,4 % | 0,817 |
| Por células de 500 m | 35,7 € | 15,9 % | 0,778 |
| Por anfitrião | 37,0 € | 16,5 % | 0,769 |
| **Por células e anfitrião** (a usada) | **37,8 €** | **17,2 %** | **0,746** |

*LightGBM sem afinação, média de 5 repetições. Todos os modelos treinam com 3 771 anúncios, para a diferença vir da divisão e não do tamanho do treino.*

- **Porquê células:** os preços de anúncios próximos são parecidos (autocorrelação espacial). Com uma divisão aleatória, o modelo é testado ao lado de anúncios que já viu. A semelhança é maior até cerca de 500 m e quase desaparece a partir de 1 km.
- **Porquê anfitrião:** quem gere vários anúncios dá-lhes preços parecidos. Nestes dados, isto engana mais do que a proximidade.
- **Conjunto de teste:** 2 814 anúncios, sem nenhuma célula nem anfitrião em comum com os 5 578 de desenvolvimento. Só é usado na avaliação final. Os outros 3 316 anúncios ficam de fora, porque os seus anfitriões também têm anúncios no teste.
- **Limitações:** anúncios junto à fronteira entre duas células continuam próximos. E esta validação é mais exigente do que o uso normal, em que costuma haver anúncios conhecidos por perto.

![Validação](reports/figures/09_validacao.png)

Para reproduzir: `uv run python -m lisbon_pricing.compare_splits`.

## Como correr

Requer o [uv](https://docs.astral.sh/uv/), que instala a versão certa do Python e das bibliotecas.

```bash
uv sync
uv run python -m lisbon_pricing.prepare   # limpa os dados
uv run pytest
uv run streamlit run app.py
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/lisbon_pricing/` | Código do projeto |
| `data/` | Dados em bruto e processados (fora do Git) |
| `notebooks/` | Análise exploratória |
| `models/` | Modelos treinados (fora do Git) |
| `reports/` | Resultados e gráficos |
| `tests/` | Testes |
| `app.py` | Demo em Streamlit |
