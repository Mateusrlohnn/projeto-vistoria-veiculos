# Feedback individualizado — Projeto Aplicado Longitudinal, M2 → M3

**Processamento de Imagens | 2026-02**

Este parecer se baseia na **avaliação documental da etapa M2**, na leitura dos repositórios e, quando disponíveis, em conferências numéricas de resultados publicados. A execução completa dos programas e a avaliação do conteúdo dos vídeos **não foram comprovadas**. O texto indica prioridades para a etapa final e não constitui uma nova rubrica nem uma nota definitiva.

## Grupo 16 — Localização de arranhões em imagens de lataria

**Integrantes:** Mateus Lohn  
**Repositório:** https://github.com/Mateusrlohnn/projeto-vistoria-veiculos

## O que já está bem encaminhado

A M2 apresenta escopo bem reduzido, referências de polígonos e comparação A/B em 54 imagens, com IoU/Dice, precisão/recall e análise de reflexos. A documentação e a organização foram consistentes.

## Principal lacuna a corrigir

Embora a configuração B reduza falsos positivos, o relatório registra queda do F1 por região; portanto a nova regra ainda não demonstra superioridade global. Variações de cor, reflexo e elementos de carroceria são pontos críticos.

## Prioridades obrigatórias de organização do trabalho final (recomendações)

1. Não ampliar para vários danos; concluir apenas **localização de arranhões em fotos próximas de lataria**, como apoio à vistoria.
2. Comparar baseline A × configuração B e, se possível, um ajuste moderado que preserve revocação sem reabrir o conjunto de teste.
3. Desagregar precisão/recall, F1 por região e IoU/Dice por tipo de cor/reflexo; mostrar quantitativamente o custo de reduzir falsos positivos.
4. Conferir a obtenção do dataset e manter o teste congelado; documentar o papel dos polígonos e critérios de pareamento.
5. Concluir demonstração com máscara, marcação da lataria, verdade-terreno e interpretação de erros; evitar apresentar o método como laudo de dano.

## Experimento final recomendado

Configuração A × B em conjunto congelado; análise de ganho de precisão versus perda de revocação e curva simples de sensibilidade do parâmetro.

## Evidência mínima para demonstrar que a prioridade foi atendida

Tabela com P/R/F1, IoU e exemplos de falso negativo em riscos finos, além de documentação de acesso ao dataset.

## Padrão de conclusão da M3

O objetivo é **concluir e avaliar um fluxo coerente de processamento de imagens**, sem ampliar desnecessariamente o problema. A versão final deve demonstrar: entrada identificada → pré-processamento pertinente → segmentação/localização ou etapa funcional equivalente → representação/descrição → decisão, classificação, contagem ou reconhecimento adequado ao problema → avaliação crítica.

**Entregas e evidências recomendadas:**

- Código e dependências organizados, com comando de reprodução e exemplo mínimo de entrada e saída; preservar o histórico e identificar o commit/tag final.
- `README.md` atualizado e `docs/relatorio_m3.md` com problema, objetivos, dados/licenças, arquitetura real, métodos e parâmetros, protocolo, resultados, discussão, limitações, referências e declaração de uso de IA generativa.
- Pelo menos uma **comparação controlada** com baseline, usando as mesmas imagens e métricas; dados de ajuste separados dos de avaliação final; apresentar uma tabela de indicadores e exemplos de acerto e erro.
- Resultados intermediários legíveis (quando pertinentes: máscaras, regiões, descritores, predições, matrizes de confusão ou CSV), com identificação das amostras e interpretação, não apenas capturas.
- Página de comunicação/itch.io atualizada, slides e apresentação de resultados com demonstração verificável; indicar claramente as contribuições de cada integrante.

Os itens acima são um roteiro de fechamento técnico alinhado aos conteúdos de classificação, avaliação, reconhecimento e experimentação da M3; **não substituem o enunciado e a rubrica específicos da avaliação M3**. Não há exigência de utilizar todas as técnicas da disciplina nem de obter resultado perfeito. É mais importante sustentar conclusões honestas com resultados reproduzíveis.

## Critério de conclusão

O projeto deve permitir identificar **o que foi implementado, como foi avaliado, quais resultados foram obtidos, onde falhou e o que permanece fora do escopo**. O grupo deve conseguir explicar cada decisão técnica e demonstrar seu funcionamento com dados conhecidos.
