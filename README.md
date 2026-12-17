# Previsão de preços de alojamento local em Lisboa

Modelo que estima o **preço por noite** de um alojamento no concelho de Lisboa a partir das suas características e localização. Dá um **intervalo de preço**, e não só um número, e **explica** os fatores que mais pesam.

**Demo:** [precos-alojamento-lisboa.streamlit.app](https://precos-alojamento-lisboa.streamlit.app/)

> Estimativa baseada em preços anunciados no Inside Airbnb. Não é aconselhamento comercial.

![Calculadora](reports/figures/14_demo.png)

## Em resumo

- **Resultado no teste:** metade das estimativas falha por menos de **15,7 %**. O erro médio é de **38 €** por noite, contra 43 € de uma regressão Ridge e 62 € da mediana por freguesia e tipo de quarto.
- **A validação aleatória enganava.** Com o mesmo modelo, dava um erro 4 € mais baixo do que uma validação com zonas e anfitriões separados. Separar os anfitriões contou mais do que separar as zonas.
- **O "preço" do Inside Airbnb não é uma tarifa base.** É uma cotação para datas concretas, e só 11 % discriminam os impostos. Foi preciso torná-los comparáveis.
- **Os intervalos foram verificados.** Na validação, os quantis 10–90 cobriam só 73 % dos preços. Depois da calibração, cobrem 84 % no teste (objetivo: 80 %).
- **Onde falha:** subestima os anúncios caros. Acima de 400 € por noite, o desvio mediano é de −34 %.

## 1. Problema

Quem anuncia um alojamento precisa de saber quanto pedem os anúncios parecidos. Uma média da freguesia não chega, porque mistura estúdios com casas para dez pessoas. E um número isolado dá uma falsa precisão: a decisão precisa também de saber **quão incerta** é a estimativa e **porquê** aquele valor.

## 2. Dados

Fonte: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Lisboa, recolhidos entre 19 e 22 de setembro de 2026, com licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Os limites das freguesias vêm da mesma fonte.

**Dados pessoais.** A ingestão só lê uma lista de colunas permitidas. Nomes, fotografias, textos de apresentação, perfis, título e descrição do anúncio e número de licença nunca entram no projeto. O identificador do anfitrião é trocado por um número baralhado, usado só para separar treino e teste. A demo contém apenas o modelo e estatísticas por freguesia.

### O que é o "preço"

É o **preço anunciado, não o preço efetivamente pago**. Cada preço é uma cotação para uma estadia concreta, com datas e número de noites próprios de cada anúncio.

- **Impostos:** são retirados quando aparecem discriminados.
- **Hóspedes:** o imposto corresponde quase sempre à taxa turística de uma pessoa (4 € por noite). Tudo indica que a cotação é para 1 hóspede, sem suplementos por hóspede extra.
- **Taxa de limpeza:** quase nunca vem discriminada, por isso não é possível saber se está incluída.

### Limpeza

| Filtro | Anúncios | Porquê |
|---|---|---|
| Ficheiro original | 25 020 | |
| Concelho de Lisboa | 17 153 | Noutros concelhos, a distância ao centro não tem o mesmo significado |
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

![Preço por freguesia](reports/figures/03_preco_freguesia.png)

Análise completa em [01_eda.ipynb](notebooks/01_eda.ipynb).

## 3. Abordagem

```mermaid
flowchart LR
    A["Inside Airbnb<br/>25 020 anúncios"] --> B["Ingestão<br/>sem dados pessoais"]
    B --> C["Limpeza<br/>11 708 anúncios"]
    C --> D["Features<br/>alojamento, comodidades,<br/>localização, estadia"]
    D --> E{"Divisão por células<br/>e anfitriões"}
    E -->|"5 578"| F["Desenvolvimento<br/>validação espacial"]
    E -->|"2 814"| G["Teste<br/>uma só avaliação"]
    F --> H["LightGBM<br/>quantis 10, 50 e 90"]
    H --> I["Calibração<br/>conformal"]
    I --> G
    I --> J["Demo Streamlit<br/>preço, intervalo, razões"]
```

### Features

| Grupo | Features |
|---|---|
| Alojamento | Capacidade, quartos, camas, casas de banho (e se é partilhada), tipo de quarto e de propriedade |
| Comodidades | Número total e 15 variáveis binárias (ar condicionado, elevador, vista, piscina, estacionamento…) |
| Localização | Coordenadas e distância à Praça do Comércio |
| Reputação | Número de reviews, avaliação geral, limpeza e localização |
| Estadia | Noites, estadia mínima, proporção de noites de sexta e sábado, antecedência |

**Testadas e excluídas:** freguesia, dados do anfitrião e preço dos vizinhos. Nenhuma baixou o erro na validação.

**O risco do preço dos vizinhos.** Se a média incluir o próprio anúncio, a resposta entra nas features: com 1 vizinho, a correlação com o próprio preço é de 0,98. Retirar só o próprio também não chega, porque cada anfitrião dá preços parecidos aos seus anúncios. Por isso foi calculado *out-of-fold* por anfitrião. Feito assim, não acrescentou nada às coordenadas. Detalhes em [02_features.ipynb](notebooks/02_features.ipynb).

### Modelos

- **Baselines:** preço mediano por freguesia e tipo de quarto, e Ridge sobre o logaritmo do preço.
- **Modelo final:** três LightGBM sobre o logaritmo do preço, para os percentis 10, 50 e 90. O logaritmo mede erros relativos: 20 € pesam muito num quarto de 40 € e pouco numa casa de 400 €.
- **Calibração conformal:** alarga o intervalo o necessário para cobrir 80 % dos anúncios que os modelos não viram.

## 4. Validação espacial e aleatória

| Validação | MAE | Erro mediano | R² (log) |
|---|---|---|---|
| Aleatória | 33,7 € | 14,4 % | 0,817 |
| Por células de 500 m | 35,7 € | 15,9 % | 0,778 |
| Por anfitrião | 37,0 € | 16,5 % | 0,769 |
| **Por células e anfitrião** (a usada) | **37,8 €** | **17,2 %** | **0,746** |

*LightGBM sem afinação, média de 5 repetições. Todos os modelos treinam com 3 771 anúncios, para a diferença vir da divisão e não do tamanho do treino.*

- **Porquê células:** os preços de anúncios próximos são parecidos (autocorrelação espacial). Com uma divisão aleatória, o modelo é testado ao lado de anúncios que já viu. A semelhança é maior até cerca de 500 m e quase desaparece a partir de 1 km.
- **Porquê anfitrião:** quem gere vários anúncios dá-lhes preços parecidos.
- **Conjunto de teste:** sem nenhuma célula nem anfitrião em comum com o desenvolvimento. Isto obriga a deixar 3 316 anúncios de fora da avaliação, porque os seus anfitriões também têm anúncios no teste.

![Validação](reports/figures/09_validacao.png)

## 5. Resultados

| Modelo | MAE | IC 95 % do MAE | Erro mediano | R² (log) |
|---|---|---|---|---|
| Mediana por freguesia e tipo | 62,5 € | 56,8–68,6 € | 26,4 % | 0,324 |
| Ridge | 43,1 € | 39,1–47,7 € | 18,4 % | 0,693 |
| **LightGBM** | **38,3 €** | **34,6–42,5 €** | **15,7 %** | **0,746** |

- **Intervalos:** contêm 83,9 % dos preços reais no teste, para um objetivo de 80 %. São um pouco largos demais em média, mas curtos nos anúncios acima de 400 € (56 %).
- **Maior erro:** nos extremos de preço. O modelo sobrestima os mais baratos (+21 % até 60 €) e subestima os mais caros.
- **O que mais pesa:** a dimensão e o tipo de alojamento. Seguem-se as reviews, as condições da estadia e a localização.

![SHAP](reports/figures/12_shap_global.png)

Resultados por freguesia e tipo de quarto, e exemplos explicados, em [resultados.md](reports/resultados.md).

## 6. Limitações

- **Preço anunciado:** ninguém garante que alguém o pagou. O filtro das reviews reduz o problema, mas não o resolve.
- **Um só snapshot:** o modelo não conhece a sazonalidade, e a estabilidade no tempo não foi testada. A maioria das cotações é para setembro e outubro.
- **Reviews e preço influenciam-se mutuamente:** os anúncios baratos têm mais reservas e, por isso, mais reviews.
- **Anúncios novos:** o modelo só aprendeu com anúncios que já têm reviews.
- **Associação, não causa:** instalar ar condicionado não garante o efeito que o modelo lhe atribui.
- **Freguesias com poucos anúncios** (Santa Clara, Carnide, Benfica): resultados pouco fiáveis.
- **O que não se vê nos dados:** fotografias, decoração e estado do imóvel.

## 7. Próximos passos

- Sazonalidade, com o `calendar.csv` e vários snapshots, treinando no mais antigo e testando no mais recente.
- Distância ao metro, a partir de dados abertos.
- Outras cidades, para ver o que o modelo aprende de geral.

## 8. Como correr

Requer o [uv](https://docs.astral.sh/uv/), que instala a versão certa do Python e das bibliotecas.

**Só a demo** (o modelo treinado está em `app_data/`):

```bash
uv run streamlit run app.py
```

**Tudo, a partir dos dados.** Descarrega `listings.csv.gz` e `neighbourhoods.geojson` para `data/raw/AAAA-MM-DD/`, com a data do snapshot, e corre por ordem:

```bash
uv run python -m lisbon_pricing.prepare          # limpa os dados
uv run python -m lisbon_pricing.compare_splits   # compara as validações
uv run python -m lisbon_pricing.select_model     # escolhe features e parâmetros (cerca de 5 min)
uv run python -m lisbon_pricing.train            # treina e calibra
uv run python -m lisbon_pricing.evaluate         # avalia no teste
uv run python -m lisbon_pricing.export_app       # exporta o modelo da demo
uv run pytest
```

### Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/lisbon_pricing/` | Código: ingestão, limpeza, features, divisões, modelos, avaliação e explicações |
| `app.py`, `app_data/` | Demo em Streamlit e os ficheiros de que precisa |
| `notebooks/` | Análise exploratória e features |
| `reports/` | Resultados, tabelas e gráficos |
| `tests/` | Testes |
| `data/`, `models/` | Dados e modelos intermédios (fora do Git) |
