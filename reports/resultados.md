# Resultados

Avaliação no conjunto de teste: 2 814 anúncios, sem nenhuma célula de 500 m nem anfitrião em comum com os 5 578 usados no desenvolvimento. O modelo, as features e os parâmetros foram escolhidos antes, só com validação cruzada espacial no desenvolvimento.

Para reproduzir: `uv run python -m lisbon_pricing.train` e `uv run python -m lisbon_pricing.evaluate`. As tabelas completas estão nos ficheiros `teste_*.csv` desta pasta.

## 1. Comparação de modelos

| Modelo | MAE | IC 95 % do MAE | Erro mediano | R² (log) | MAE na validação |
|---|---|---|---|---|---|
| Mediana por freguesia e tipo | 62,5 € | 56,8–68,6 € | 26,4 % | 0,324 | 62,3 € |
| Ridge (log do preço) | 43,1 € | 39,1–47,7 € | 18,4 % | 0,693 | 45,7 € |
| **LightGBM (log do preço)** | **38,3 €** | **34,6–42,5 €** | **15,7 %** | **0,746** | **37,4 €** |

- **Metade das estimativas falha por menos de 15,7 %.** O MAE é mais alto do que isto sugere porque os anúncios muito caros pesam muito: 1 % dos anúncios causa 14 % do erro total.
- **O ganho sobre o Ridge é real, mas moderado:** 4,8 € por noite (IC 95 %: 3,6–6,1 €).
- **O erro no teste é parecido com o da validação** (38,3 € e 37,4 €), por isso a validação espacial não era otimista.
- Os intervalos de confiança são calculados por *bootstrap* de anfitriões, porque os anúncios do mesmo anfitrião não são independentes.

**Alteração feita depois de ver o teste.** Na primeira execução, o Ridge usava todas as features e tinha um MAE de 60,2 €. A causa era o número de anúncios do anfitrião, que vai até 46 no desenvolvimento e chega a 359 no teste. O Ridge passou a usar as mesmas features do LightGBM, o que o beneficia. O LightGBM não foi alterado.

## 2. Intervalos de preço

Objetivo: o intervalo 10–90 deve conter 80 % dos preços reais.

| | Cobertura | Abaixo | Acima | Largura mediana |
|---|---|---|---|---|
| Validação, sem calibração | 72,6 % | 14,3 % | 13,1 % | 72 € |
| Validação, com calibração | 80,0 % | 10,0 % | 10,0 % | 87 € |
| Teste, sem calibração | 77,3 % | 9,5 % | 13,3 % | 81 € |
| **Teste, com calibração** | **83,9 %** | 6,1 % | 10,0 % | 97 € |

- Na validação, os quantis cobriam só 73 % dos preços. A **calibração conformal** alarga os dois extremos em cerca de 5 %, o necessário para chegar a 80 %.
- No teste, a cobertura fica **acima do objetivo** (IC 95 %: 82,0–85,7 %): os intervalos são um pouco mais largos do que o necessário. Uma explicação provável é que a margem foi calculada com modelos treinados com menos anúncios do que o modelo final.
- A cobertura é uma média. **Nos anúncios acima de 400 € é só de 56 %**, por isso o intervalo não é de confiança no segmento de luxo.

![Intervalos](figures/11_intervalos.png)

## 3. Onde o modelo erra mais

### Por tipo de alojamento

| Tipo | Anúncios | MAE | Erro mediano | Cobertura |
|---|---|---|---|---|
| Casa inteira | 2 369 | 41,8 € | 15,3 % | 84,7 % |
| Quarto privado | 431 | 19,1 € | 18,2 % | 79,6 % |
| Quarto partilhado | 8 | 8,2 € | 17,0 % | 100 % |
| Quarto de hotel | 6 | 50,0 € | 27,8 % | 83,3 % |

Os quartos privados têm menos erro em euros, porque são mais baratos, mas mais erro relativo. Com 8 e 6 anúncios, os dois últimos tipos não permitem conclusões.

### Por preço real

| Preço real | Anúncios | Erro mediano | Desvio mediano | Cobertura |
|---|---|---|---|---|
| Até 60 € | 184 | 22,2 % | +21,3 % | 70,1 % |
| 60–100 € | 376 | 15,8 % | +9,5 % | 81,6 % |
| 100–150 € | 896 | 11,9 % | +2,8 % | 91,7 % |
| 150–250 € | 905 | 15,1 % | −8,8 % | 87,8 % |
| 250–400 € | 340 | 21,6 % | −19,5 % | 72,4 % |
| Mais de 400 € | 113 | 33,8 % | −33,8 % | 55,8 % |

É o padrão mais importante: o modelo **puxa os extremos para o centro**. Parte disto é inevitável em qualquer modelo com erro, porque agrupar pelo preço real junta nos extremos os casos em que o preço foi invulgar. O resto vem do que os dados não dizem: decoração, qualidade das fotografias, estado do imóvel ou vista concreta.

### Por freguesia

![Erros](figures/10_erros.png)

- **Menor erro:** Alcântara, São Vicente e Ajuda (cerca de 12 %).
- **Maior erro:** Olivais, Campolide e Belém (20–22 %). São zonas com poucos anúncios e, por isso, com menos exemplos parecidos no treino.
- **Penha de França e Campolide são sobrestimadas** (+17 % e +19 %), e **Campo de Ourique é subestimado** (−11 %).
- **Marvila** tem o maior MAE (129 €), mas só tem 11 anúncios no teste.
- As freguesias com menos de 20 anúncios no teste não permitem conclusões.

## 4. O que mais pesa no preço (SHAP)

![SHAP global](figures/12_shap_global.png)

![SHAP detalhe](figures/13_shap_detalhe.png)

- **Dimensão e tipo** dominam: mudam o preço em média 20 % e 17 %.
- **A localização pesa menos do que se esperaria (6,6 %)**, porque só se compara dentro do concelho e a avaliação da localização está no grupo das reviews.
- **Mais reviews no último ano estão associadas a preços mais baixos.** O sentido provável é o inverso: os anúncios baratos têm mais reservas e, por isso, mais reviews.
- O SHAP explica **o modelo**, não causas. O ar condicionado pode estar a representar renovações recentes; instalá-lo não garante um preço mais alto.

## 5. Exemplos explicados

Os anúncios foram escolhidos por regra e não à mão. Cada percentagem é o efeito desse fator face ao valor de base do modelo, e os efeitos multiplicam-se.

**Casa inteira com preço mediano** (Arroios). Preço real: 160 €. Estimativa: 210 € (intervalo 133–306 €).

- Dimensão (7 hóspedes, 3 quartos, 2 casas de banho): +61 %
- Tipo de alojamento (casa inteira): +13 %
- Reputação (4,80 em 5, 292 reviews): −9 %
- Condições da estadia (1 noite): +9 %
- Não indica ar condicionado: −6 %

O modelo espera mais de uma casa para 7 pessoas, mas o preço real está dentro do intervalo.

**Quarto privado com preço mediano** (São Vicente). Preço real: 68 €. Estimativa: 80 € (intervalo 60–108 €).

- Tipo de alojamento (quarto privado): −17 %
- Dimensão (2 hóspedes, 1 quarto, 1 casa de banho): −15 %
- Não indica ar condicionado: −6 %
- Condições da estadia (2 noites): −6 %
- Não indica máquina de lavar loiça: −4 %

**O maior erro relativo do teste** (casa inteira, Misericórdia). Preço real: 137 €. Estimativa: 404 € (intervalo 210–725 €).

- Dimensão (16 hóspedes, 4 quartos, 2 casas de banho): +144 %
- Tipo de alojamento (casa inteira): +15 %
- Condições da estadia (1 noite): +9 %
- Reputação (4,71 em 5, 363 reviews): −8 %
- Localização (a 1,0 km da Praça do Comércio): +6 %

A cotação parece ser para 1 hóspede. Se este anúncio cobrar suplemento por cada hóspede extra, o preço real para 16 pessoas será muito mais alto do que os 137 € observados. Os dados não permitem confirmá-lo.

## 6. Que features valem a pena

Validação cruzada espacial no desenvolvimento, média de 5 repetições (desvio-padrão entre 0,07 e 0,20 €):

| Variante | MAE |
|---|---|
| Todas as features | 37,6 € |
| Todas + preço dos vizinhos | 37,7 € |
| Sem reviews | 41,2 € |
| Sem comodidades | 40,2 € |
| Sem condições da cotação | 39,9 € |
| Sem localização | 39,7 € |
| Sem anfitrião | 37,7 € |
| Sem freguesia | 37,5 € |
| **Sem anfitrião nem freguesia (final)** | **37,4 €** |

O **preço dos vizinhos**, a feature com maior risco de leakage, não melhora o modelo: as coordenadas já dão essa informação. Ficou de fora, tal como os dados do anfitrião e a freguesia.
