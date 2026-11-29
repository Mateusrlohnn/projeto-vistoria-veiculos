# Diário de decisões — M3

Registro cronológico das decisões da M3 (28/11/2026, branch `m3`). Cada
entrada indica o commit correspondente.

## 1. Mapeamento do que faltava

Confrontei o enunciado e a rubrica da M3-A com o estado da M2 (README,
`relatorio_m2.md` §8). O que faltava: uma **ablação** que isolasse um
componente (A × B muda tudo de uma vez), o classificador prometido, a saída
em caixas, o relatório final e a tag.

**Decisão:** o experimento antes/depois com fotos próprias **sai do escopo**.
Exigiria de 10 a 20 pares fotografados com captura controlada e marcação
manual, inviável no prazo. Uma versão sintética (risco desenhado
digitalmente) teria validade fraca. Fica registrado como trabalho futuro.

## 2. Ablação do fechamento — `8375681`

- Hipótese da M2: a elipse 5 × 5 não reconecta traços de 1 px, e um
  fechamento linear orientado (8 ângulos) aumentaria o recall.
- Só a operação `fechar` foi trocada (7 variantes). Avaliação no ajuste.
- **Resultado:** a elipse continua com o melhor F1 (0,076). O linear fica
  entre 0,048 e 0,059 e gera mais FP. **Decisão:** manter a elipse. A
  hipótese foi refutada e o gargalo parece ser o limiar p98, não o
  fechamento.
- Teste unitário novo confirma que o fechamento linear fecha lacunas sem
  engordar o traço, ou seja, a implementação funciona e a hipótese é que
  não se sustentou.

## 3. Classificador — `9746235`

- Substitui só a regra de decisão. O pré-filtro de tamanho e a segmentação
  são os mesmos de B, para isolar a decisão.
- Validação por 4 blocos de captura contíguos no ajuste, com o F1 do
  pipeline como critério.
- Primeira rodada: o limiar escolhido (0,2) caiu na borda da grade. Ampliei
  a grade para 0,05–0,7 (ainda só no ajuste). Novo ótimo: 0,05, também na
  borda, o que indica que o modelo maximiza o F1 aprovando quase tudo.
- O ajuste tem apenas **14 regiões positivas**. Considerei usar as 79 imagens
  descartadas para treino e **rejeitei**: foram excluídas por licença (CarDD,
  Adobe Stock, origem desconhecida), e isso vale para qualquer uso.
- **Resultado no CV:** regra 0,088 ± 0,050 contra RF 0,073 ± 0,048.
  **Decisão:** sistema final = B, decidido antes de olhar o teste. C é
  avaliado no teste só como registro da ablação.

## 4. Saída em caixas — `05af76d`

`src/detectar.py` recebe fotos sem anotação e grava as caixas na
resolução original (imagem + JSON) e a máscara. Salvo em JPG para não
inflar o repositório (os PNG tinham 1–2 MB). Teste novo verifica a
conversão de escala.

## 5. Avaliação final — `7a26eeb`

- Rodei A, B e C no teste com as configurações congeladas, depois a
  ablação do fechamento no teste.
- **Conferência:** A e B reproduzem exatamente a M2, ou seja, a
  refatoração da etapa de decisão não mudou o comportamento.
- Os tempos da primeira rodada estavam inflados (4 processos em
  paralelo). Refiz em sequência para medir.
- Acrescentei o IC bootstrap do F1 (pareado) e a análise por brilho e
  reflexo, que mostrou que B só supera A nas fotos claras.
- Os resultados não favorecem a M3: nenhuma configuração supera o F1 de A
  no teste completo. Registrei isso como está.

## 6. Documentação

Relatório final (`docs/relatorio_final.md`), este diário e a atualização do
README. A devolutiva da M2 ficou marcada como `[PREENCHER]` no relatório
§10 até eu confirmar o conteúdo.
