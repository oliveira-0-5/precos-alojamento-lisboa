# Previsão de preços de alojamento local em Lisboa

Modelo que estima o **preço por noite** de um alojamento no concelho de Lisboa a partir das suas características e localização. Dá um **intervalo de preço**, e não só um número, e uma **explicação** dos fatores que mais pesam.

> Estimativa baseada em preços anunciados no Inside Airbnb. Não é aconselhamento comercial.

**Estado:** em desenvolvimento (etapa 1 de 8 concluída: estrutura do projeto).

## Dados

Fonte: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Lisboa, com licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Os dados não são versionados no Git. Descarrega-os para uma pasta com a data do snapshot:

```
data/raw/AAAA-MM-DD/listings.csv.gz
data/raw/AAAA-MM-DD/neighbourhoods.geojson
```

- **Âmbito:** só o concelho de Lisboa. O ficheiro original pode incluir outros concelhos, onde a distância ao centro não tem o mesmo significado.
- **Preço:** é o preço anunciado, não o preço efetivamente pago.
- **Dados pessoais:** nomes, fotografias, textos de apresentação e perfis dos anfitriões são removidos na ingestão.

## Como correr

Requer o [uv](https://docs.astral.sh/uv/), que instala a versão certa do Python e das bibliotecas.

```bash
uv sync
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
