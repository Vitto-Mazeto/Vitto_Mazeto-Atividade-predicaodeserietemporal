# Previsão de Vendas de Ingressos de Cinema: Comparação entre Prophet e LSTM

## 1. Resumo Executivo

Este trabalho apresenta o desenvolvimento e comparação de dois modelos de previsão de séries temporais aplicados aos dados de vendas de ingressos de cinema: Prophet (Facebook) e LSTM (Long Short-Term Memory). O objetivo é avaliar qual modelo oferece melhor desempenho na previsão de vendas totais diárias.

**Principais Resultados:**
- Ambos os modelos apresentaram desempenho insatisfatório com R² negativo
- LSTM obteve menor RMSE (5.42e8 vs 6.16e8)
- Prophet obteve menor MAPE (2753% vs 3305%)
- Nenhum modelo demonstrou capacidade preditiva adequada para uso em produção

---

## 2. Introdução

### 2.1 Contexto

O dataset utilizado contém registros de vendas de ingressos de cinema coletados entre maio e novembro de 2018, totalizando 142.524 registros distribuídos em 14 colunas. As principais variáveis incluem data, vendas totais, quantidade de ingressos, preço médio e taxa de ocupação.

### 2.2 Objetivo

Desenvolver modelos preditivos capazes de prever vendas totais diárias de ingressos utilizando:
1. Prophet - modelo de série temporal aditivo desenvolvido pelo Facebook
2. LSTM - rede neural recorrente especializada em sequências temporais

---

## 3. Metodologia

### 3.1 Preparação dos Dados

**Agregação Temporal:**
- Os dados foram agrupados por data, somando as vendas totais de todas as sessões do mesmo dia
- Período analisado: 186 dias (aproximadamente 6 meses)

**Divisão dos Dados:**
- Treinamento: 80% (primeiros 148 dias)
- Teste: 20% (últimos 47 dias)
- Não foi utilizada validação cruzada temporal devido ao tamanho limitado do dataset

### 3.2 Modelo Prophet

**Configuração:**
- Sazonalidade anual: desativada (dataset inferior a 1 ano)
- Sazonalidade semanal: ativada
- Sazonalidade diária: desativada
- Modo de sazonalidade: multiplicativo
- Changepoint prior scale: 0.05

**Justificativa:**
O Prophet foi escolhido por sua capacidade de capturar múltiplos padrões sazonais e tendências, além de ser robusto a dados ausentes e outliers, características comuns em dados de vendas.

### 3.3 Modelo LSTM

**Arquitetura:**
```
Camada 1: LSTM(50 unidades, return_sequences=True)
Dropout: 0.2
Camada 2: LSTM(50 unidades)
Dropout: 0.2
Camada Densa: 25 unidades
Saída: 1 unidade
```

**Hiperparâmetros:**
- Tamanho da sequência: 30 dias
- Batch size: 32
- Épocas máximas: 100
- Early stopping: paciência de 10 épocas
- Otimizador: Adam
- Função de perda: MSE

**Pré-processamento:**
- Normalização MinMax (0-1)
- Criação de sequências sliding window

---

## 4. Métricas de Avaliação

### 4.1 Métricas Utilizadas

**1. RMSE (Root Mean Squared Error)**
- Penaliza fortemente grandes desvios
- Mesma unidade da variável alvo (Reais)
- Útil quando erros grandes são críticos para o negócio

**2. MAE (Mean Absolute Error)**
- Mais robusto a outliers que RMSE
- Interpretação direta como erro médio em Reais
- Fornece magnitude típica do erro

**3. MAPE (Mean Absolute Percentage Error)**
- Erro percentual médio
- Permite comparação entre séries de diferentes escalas
- Amplamente utilizado em forecasting de vendas

**4. R² Score (Coeficiente de Determinação)**
- Indica proporção da variância explicada
- Valores negativos indicam modelo pior que a média
- Complementa métricas de erro absoluto

### 4.2 Justificativa Teórica

A escolha destas métricas baseia-se no trabalho seminal de Hyndman & Koehler (2006), que estabelece boas práticas para avaliação de modelos de forecasting. Os autores recomendam:

1. **Uso combinado de métricas escaladas e percentuais** - RMSE/MAE capturam magnitude absoluta, enquanto MAPE fornece perspectiva relativa
2. **Evitar dependência única de uma métrica** - diferentes métricas revelam diferentes aspectos do desempenho
3. **Considerar o contexto do negócio** - para vendas, erros percentuais são particularmente relevantes

**Referência:**
> Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679-688. DOI: 10.1016/j.ijforecast.2006.03.001

---

## 5. Resultados

### 5.1 Desempenho Comparativo

| Métrica | Prophet | LSTM | Melhor Modelo |
|---------|---------|------|---------------|
| RMSE | 6.16e+08 | 5.42e+08 | LSTM |
| MAE | 5.22e+08 | 5.24e+08 | Prophet |
| MAPE (%) | 2753% | 3305% | Prophet |
| R² Score | -10.45 | -7.85 | LSTM |

### 5.2 Análise dos Resultados

**Desempenho Absoluto:**
- O RMSE apresenta valores na ordem de centenas de milhões, indicando erros substanciais em termos absolutos
- O MAE mostra que, em média, os modelos erram aproximadamente 520 milhões de reais nas previsões
- Ambos os modelos têm erro médio próximo à magnitude das vendas reais

**Desempenho Relativo:**
- MAPE acima de 100% em ambos os modelos indica que os erros percentuais são maiores que os valores reais
- MAPE acima de 2000% demonstra falha crítica na capacidade preditiva
- Modelos não conseguem capturar adequadamente o padrão de vendas

**Qualidade do Ajuste:**
- R² negativo em ambos os modelos indica que performam pior que um modelo baseline (média simples)
- R² de -10.45 (Prophet) e -7.85 (LSTM) demonstram ajuste muito inadequado aos dados
- Os modelos estão adicionando variância em vez de explicá-la

### 5.3 Padrões Observados

**Prophet:**
- Capturou sazonalidade semanal visível no gráfico
- Apresentou bandas de confiança amplas
- Tendência geral acompanha vagamente o padrão real
- Subestima consistentemente picos de vendas

**LSTM:**
- Não conseguiu capturar variações de curto prazo
- Apresentou previsões mais suaves que a realidade
- Dificuldade em aprender padrões irregulares
- Possível overfitting aos dados de treino

---

## 6. Discussão

### 6.1 Limitações Identificadas

**1. Qualidade dos Dados:**
- Dataset relativamente pequeno (186 dias)
- Período limitado não permite capturar sazonalidades anuais
- Alta volatilidade nas vendas diárias
- Possíveis outliers não tratados

**2. Características da Série Temporal:**
- Padrão não estacionário com variância crescente
- Presença de ruído significativo
- Mudanças abruptas não explicadas por variáveis disponíveis
- Possível influência de fatores externos não modelados (feriados, lançamentos especiais)

**3. Limitações dos Modelos:**
- Prophet assume padrões sazonais regulares
- LSTM pode necessitar de mais dados para aprendizado efetivo
- Ausência de variáveis exógenas relevantes (gênero do filme, marketing, competição)

### 6.2 Comparação entre Modelos

**Prophet:**
- Vantagens: Interpretabilidade, decomposição de componentes, tratamento automático de sazonalidade
- Desvantagens: Assume padrões regulares, não captura complexidade não-linear
- Performance: Ligeiramente melhor em MAPE e MAE

**LSTM:**
- Vantagens: Capacidade de aprender padrões complexos, memória de longo prazo
- Desvantagens: Requer mais dados, menos interpretável, sensível a hiperparâmetros
- Performance: Melhor RMSE e R², mas ainda inadequado

---

## 7. Conclusões

### 7.1 Principais Achados

1. **Nenhum modelo demonstrou capacidade preditiva adequada** para o dataset analisado, conforme evidenciado pelos R² negativos e MAPE acima de 2000%

2. **LSTM apresentou desempenho marginalmente superior em RMSE** (12% menor), indicando menor sensibilidade a erros extremos

3. **Prophet foi marginalmente melhor em termos percentuais** (MAPE 20% menor), mas ambos permanecem inadequados

4. **A alta volatilidade e possível influência de fatores externos não modelados** limitam severamente a previsibilidade das vendas diárias

### 7.2 Recomendações

**Para Melhoria dos Modelos:**

1. **Enriquecimento dos dados:**
   - Incluir variáveis exógenas (gênero do filme, orçamento, críticas, marketing)
   - Adicionar indicadores de contexto (feriados, eventos especiais, competição)
   - Expandir série temporal para capturar sazonalidade anual

2. **Engenharia de features:**
   - Criar variáveis defasadas (lags)
   - Médias móveis
   - Indicadores de tendência
   - Features de calendário (dia da semana, fim de semana, feriados)

3. **Alternativas de modelagem:**
   - Modelos ensemble (combinação Prophet + LSTM)
   - XGBoost ou Random Forest para séries temporais
   - Modelos ARIMA/SARIMA
   - Abordagem hierárquica (prever por cinema/filme)

4. **Ajuste de granularidade:**
   - Agregar por semana em vez de dia (reduzir ruído)
   - Prever faixas em vez de valores pontuais
   - Implementar previsão probabilística com intervalos de confiança

**Para Aplicação Prática:**

Dada a performance insatisfatória atual, os modelos **não devem ser utilizados em produção** sem melhorias substanciais.