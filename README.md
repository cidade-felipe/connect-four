# Aplicação do Algoritmo MinMax em Connect Four

## Identificação acadêmica

| Campo       | Informação                                    |
|-------------|-----------------------------------------------|
| Disciplina  | Inteligência Artificial                       |
| Docente     | Professora Eliane Pozzebon                    |
| Acadêmico   | Felipe Cidade Soares                          |
| Instituição | Universidade Federal de Santa Catarina (UFSC) |

## Resumo

Este projeto apresenta a implementação de um agente inteligente para o jogo Connect Four (Conecta 4), utilizando o algoritmo MinMax, formalmente conhecido como Minimax, com poda alpha-beta. O sistema foi desenvolvido em Python, com apoio das bibliotecas `numpy` e `pygame`, combinando modelagem do problema, tomada de decisão adversarial e interface gráfica interativa. O objetivo central do trabalho é demonstrar, de forma prática, como técnicas clássicas de busca em jogos de soma zero podem ser aplicadas para construir uma inteligência artificial capaz de avaliar estados do tabuleiro, antecipar jogadas futuras e selecionar ações competitivas em tempo hábil.

Do ponto de vista acadêmico, o projeto materializa conceitos fundamentais da disciplina de Inteligência Artificial, como representação de estados, geração de ações, definição de estados terminais, avaliação heurística e otimização da busca. Do ponto de vista prático, a utilização da poda alpha-beta reduz o custo computacional da exploração da árvore de jogo, tornando a experiência mais fluida e viável em computadores convencionais, sem necessidade de infraestrutura especializada.

**Palavras-chave:** Inteligência Artificial, MinMax, Minimax, poda alpha-beta, jogos adversariais, heurística, Connect Four.

## Objetivo do trabalho

O trabalho tem como objetivo implementar e documentar uma aplicação do algoritmo MinMax em um ambiente clássico de decisão adversarial. A escolha do jogo Connect Four é tecnicamente adequada porque ele possui regras bem definidas, estado observável, ações discretas, dois agentes com objetivos opostos e ausência de aleatoriedade, características que o tornam um problema exemplar para estudo de busca em árvores de decisão.

Em termos de aprendizagem, o projeto permite:

- aplicar conceitos teóricos de IA em um sistema executável;
- observar o impacto da profundidade de busca na qualidade das decisões;
- compreender como heurísticas substituem a avaliação exata quando a busca exaustiva é inviável;
- analisar o ganho de eficiência promovido pela poda alpha-beta.

## Definição do problema

No Connect Four, dois jogadores alternam turnos inserindo peças em um tabuleiro vertical de 6 linhas por 7 colunas. A peça ocupa sempre a menor posição livre da coluna escolhida, simulando o efeito da gravidade. Vence quem alinhar quatro peças consecutivas na horizontal, vertical ou diagonal.

Sob a ótica da Inteligência Artificial, trata-se de um problema com as seguintes propriedades:

- ambiente determinístico;
- jogo de soma zero;
- informação perfeita;
- ações discretas e finitas;
- alternância entre agente maximizador e agente minimizador.

Essas características justificam o uso do Minimax, pois a decisão ótima depende da hipótese de que o oponente também atua racionalmente, buscando minimizar a utilidade do agente adversário.

## Fundamentação teórica

### Algoritmo MinMax

O algoritmo MinMax modela o processo decisório em jogos competitivos de dois jogadores. A árvore de jogo é construída a partir do estado atual e expandida em profundidade. Em cada nível:

- o nó MAX representa a vez da IA, que procura maximizar a utilidade;
- o nó MIN representa a vez do jogador humano, assumido como um oponente racional que procura minimizar a utilidade da IA.

Ao propagar os valores das folhas para a raiz, o algoritmo seleciona a jogada que oferece o melhor resultado possível para a IA no pior cenário plausível.

### Poda alpha-beta

A poda alpha-beta é uma otimização do Minimax. Em vez de analisar todos os ramos possíveis da árvore, ela elimina caminhos que já se mostraram incapazes de influenciar a decisão final. Na prática, isso reduz o número de estados avaliados e melhora o tempo de resposta.

Esse ganho é relevante em contexto real porque:

- reduz latência entre a jogada do usuário e a resposta da IA;
- diminui consumo de CPU;
- permite aprofundar a busca sem comprometer a usabilidade da aplicação.

### Avaliação heurística

Como não é viável expandir a árvore até o final em todas as jogadas, o projeto utiliza uma função heurística para estimar a qualidade de estados intermediários. A heurística adotada considera:

- vitórias imediatas;
- sequências promissoras com 2 ou 3 peças;
- ameaças do oponente que precisam ser bloqueadas;
- vantagem posicional na coluna central.

Essa estratégia é coerente com a dinâmica do Connect Four, pois controlar o centro tende a aumentar o número de combinações futuras possíveis.

## Modelagem e implementação

### Representação do tabuleiro

O tabuleiro é representado por uma matriz `numpy` de dimensão `6 x 7`, em que:

- `0` representa célula vazia;
- `1` representa peça do jogador humano;
- `2` representa peça da IA.

Essa escolha simplifica a manipulação do estado, a verificação de jogadas válidas e o cálculo heurístico.

### Regras implementadas

O código implementa explicitamente:

- criação do tabuleiro vazio;
- inserção de peça respeitando a gravidade;
- validação de colunas disponíveis;
- identificação da próxima linha livre;
- detecção de vitória horizontal, vertical e diagonal;
- detecção de empate quando não há mais colunas válidas.

### Função heurística

O processo de avaliação foi estruturado em duas etapas:

1. `score_window(window, piece)`, que pontua janelas de quatro posições;
2. `score_position(board, piece)`, que percorre o tabuleiro inteiro e agrega as pontuações.

Os critérios implementados no código são:

- `+100` para uma janela com 4 peças da IA;
- `+5` para 3 peças da IA e 1 espaço vazio;
- `+2` para 2 peças da IA e 2 espaços vazios;
- `-4` para uma ameaça do oponente com 3 peças e 1 espaço vazio;
- bônus adicional para peças posicionadas na coluna central.

Essa modelagem busca equilibrar ataque e defesa. Em termos práticos, isso melhora a competitividade da IA sem exigir busca completa, o que reduz custo computacional e torna a solução mais sustentável para execução local.

### Configuração da busca

No estado atual do projeto, a profundidade de busca está configurada como:

```python
DEPTH = 5
```

Essa escolha representa um compromisso entre qualidade estratégica e desempenho. Profundidades maiores podem aumentar a qualidade da decisão, mas elevam o tempo de processamento. Profundidades menores tornam a IA mais rápida, porém potencialmente mais vulnerável a armadilhas táticas.

### Interface e interação

A interface gráfica foi construída com `pygame` e oferece:

- renderização visual do tabuleiro;
- animação de queda das peças;
- indicação do turno atual;
- peça flutuante acompanhando o mouse no turno do jogador;
- tela final com opção de reinício (`R`) ou saída (`Q`).

Além de melhorar a experiência do usuário, a interface ajuda na demonstração didática do algoritmo, permitindo visualizar o jogo como um laboratório interativo de tomada de decisão.

## Estrutura do projeto

```text
connect-four/
├── .gitignore
├── connect_four.py
├── requirements.txt
├── README.md
└── LICENSE
```

### Descrição dos arquivos

- `connect_four.py`: implementação completa da lógica do jogo, heurística, algoritmo MinMax com poda alpha-beta e interface gráfica.
- `requirements.txt`: lista de dependências necessárias para execução.
- `README.md`: documentação acadêmica do projeto.
- `LICENSE`: licença de uso do repositório.

## Requisitos e execução

### Dependências

O projeto utiliza:

- `numpy==2.4.4`
- `pygame==2.6.1`

### Ambiente virtual

O repositório já contém uma pasta `venv`, o que indica que o projeto foi configurado com ambiente virtual isolado. Caso seja necessário recriar o ambiente, o procedimento recomendado é:

```powershell
python -m venv venv
```

Ativação no PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Instalação das dependências:

```powershell
pip install -r requirements.txt
```

### Execução

Para iniciar a aplicação:

```powershell
python connect_four.py
```

## Como utilizar

Durante a partida:

- o jogador humano inicia o jogo;
- a escolha da jogada é feita com o mouse, clicando na coluna desejada;
- a IA responde automaticamente após calcular a melhor ação com MinMax;
- ao final da partida, pressione `R` para reiniciar ou `Q` para encerrar.

## Análise técnica da solução

### Pontos fortes

- implementação fiel ao modelo clássico de jogos adversariais;
- uso de poda alpha-beta para ganho de eficiência;
- heurística simples, legível e coerente com o domínio do problema;
- interface visual suficiente para demonstração prática e acadêmica.

### Trade-offs principais

**Complexidade:** o Minimax continua sendo custoso em profundidades mais altas, mesmo com poda.

**Custo de implementação:** a solução atual tem custo moderado e boa relação entre simplicidade e resultado.

**Escalabilidade:** adequada para um jogo de porte pequeno, mas insuficiente para problemas com fator de ramificação muito maior.

**Manutenção:** o código é relativamente organizado e compreensível, o que favorece evolução incremental.

**Performance:** satisfatória para uso local e demonstração em sala, mas dependente da profundidade configurada e do hardware disponível.

## Limitações

Embora a solução cumpra bem seu objetivo didático, algumas limitações devem ser reconhecidas:

- a IA depende de profundidade fixa, o que pode gerar efeito horizonte;
- a heurística não garante jogo perfeito, apenas boa aproximação;
- não há ordenação explícita de jogadas para maximizar ainda mais o benefício da poda alpha-beta;
- o projeto não possui, no estado atual, suíte automatizada de testes unitários;
- não há instrumentação de logging ou métricas para análise de desempenho em diferentes cenários.

Reconhecer essas limitações é importante porque, em ambiente real, desempenho observável e confiabilidade são tão importantes quanto a corretude conceitual.

## Possibilidades de validação

Para fortalecer o caráter acadêmico e experimental do trabalho, recomenda-se validar a solução com:

- testes unitários para funções como `winning_move`, `is_valid_location`, `get_next_open_row` e `score_position`;
- cenários controlados com vitórias horizontais, verticais e diagonais;
- comparação entre diferentes profundidades de busca, medindo tempo de resposta e qualidade da jogada;
- partidas repetidas contra usuários humanos para avaliação qualitativa;
- coleta de tempos médios por jogada da IA para observar o impacto da poda alpha-beta.

Essas validações são relevantes porque transformam o projeto de uma simples demonstração funcional em um artefato mais robusto, com maior valor acadêmico e melhor capacidade de sustentar conclusões.

## Trabalhos futuros

Como evolução natural do projeto, podem ser considerados:

- ordenação de jogadas para aumentar a eficiência da poda alpha-beta;
- ajuste fino da heurística com pesos mais sofisticados;
- inclusão de níveis de dificuldade dinâmicos;
- criação de testes automatizados;
- registro de métricas de desempenho;
- comparação com outras abordagens, como Monte Carlo Tree Search ou aprendizado por reforço.

## Conclusão

Este trabalho demonstra que o algoritmo MinMax, quando combinado com poda alpha-beta e uma heurística apropriada, é suficiente para produzir um agente competitivo em Connect Four, com desempenho compatível com uso interativo. A implementação mostra, na prática, como conceitos centrais de Inteligência Artificial podem ser traduzidos em uma aplicação executável, visual e pedagogicamente útil.

Mais do que resolver um jogo, o projeto evidencia um ponto importante da área: boas decisões em sistemas inteligentes dependem do equilíbrio entre qualidade analítica e custo computacional. Nesse sentido, a solução desenvolvida atende bem ao propósito da disciplina, pois une fundamentação teórica, implementação prática e espaço claro para experimentação e melhoria contínua.

## Referências bibliográficas sugeridas

- RUSSELL, Stuart; NORVIG, Peter. *Artificial Intelligence: A Modern Approach*.
- KNUTH, Donald E.; MOORE, Ronald W. *An Analysis of Alpha-Beta Pruning*.
- Materiais e anotações da disciplina de Inteligência Artificial da Universidade Federal de Santa Catarina.
