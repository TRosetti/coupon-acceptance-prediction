# Guia do capstone 1: ML Zoomcamp 2026

**Prazo de entrega: segunda, 4/1/2027, às 23:00 UTC (20:00 em Brasília).** Confira o horário logado. O plano é deixar **pronto até 20/12** e enviar assim que a plataforma abrir, porque o Natal e o Ano-Novo caem no meio.
**Avaliar 3 projetos de colegas: até segunda, 11/1/2027.** Se eu não avaliar, reprovo no capstone.

- Meu repositório: https://github.com/TRosetti/coupon-acceptance-prediction
- Plataforma (envio): https://courses.datatalks.club/ml-zoomcamp-2026/project/capstone1 (em 9/12 ainda dizia "Submissions are not open yet")
- Critérios de avaliação: https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/main/projects/README.md
- Política de uso de IA (permitido; avisar é opcional): https://datatalksclub.github.io/docs/courses/zoomcamp-logistics/ai-usage/
- Meu midterm, para consultar como referência: https://github.com/TRosetti/ml-zoomcamp-midterm

**Projeto:** prever se um motorista aceita um cupom de desconto de um bar, café ou restaurante, a partir do contexto (para onde vai, com quem está, horário, clima, tipo e validade do cupom) e do perfil dele. Dataset *In-Vehicle Coupon Recommendation*, da UCI (CC BY 4.0). O alvo é a coluna `Y` (1 = aceitou).

**Regra de todo dia:** fechar o dia com commit e push.

---

## Regras que mudam em relação ao midterm

1. **Repositório novo, dataset novo, notebook novo.** Reaproveitar o midterm, mesmo que em parte, dá **0 pontos** no capstone. Posso olhar o midterm para lembrar *como* se faz cada etapa, mas não copiar análise, texto nem código.
2. **Datasets proibidos** (usados nas aulas e nas lições de casa): preço de carros, eficiência de combustível de carros, churn de telecom, lead scoring do curso, risco de crédito, classificação de roupas, cabelo liso/cacheado. O Bank Marketing, que caiu na lição de casa de 2024, também fica de fora.
3. **A nuvem desta vez entra.** O critério aceita "cluster Kubernetes local", então dá para ganhar os 2 pontos com o `kind`, sem cartão de crédito. No midterm eu perdi esses 2 pontos.

### Se preferir outro dataset

Alternativa já conferida: *Online News Popularity*, da UCI (CC BY 4.0). São 39.644 notícias, e a ideia é prever quantos compartilhamentos cada uma vai ter. É um problema de **regressão**, então dá trabalho novo: as aulas 2.x que pulei no midterm. Armadilhas: a coluna `shares` é muito assimétrica (mediana de 1.400, máximo de 843.300; usar `np.log1p`), 60 dos 61 nomes de coluna começam com espaço, `url` e `timedelta` não servem como features, e o CSV tem 24 MB.
**Recomendo o dos cupons:** é classificação, como no midterm, então sobra tempo para o Kubernetes.

---

## 0. Antes de começar (uns 20 min)

**Já feito em 9/12:** repositório criado no GitHub, ambiente uv com as dependências (`pyproject.toml` + `uv.lock`), dataset em `data/` e README inicial.

- [ ] **Midterm:** entrar na plataforma e conferir se as **minhas 3 avaliações de colegas** contaram. As notas ainda não tinham saído em 9/12.

### Preparar o outro PC (uma vez)

O que já estiver instalado do midterm, pular.

| | Mac | Windows | Linux |
|---|---|---|---|
| **uv** | `brew install uv` | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| **Necessário para o XGBoost** | `brew install libomp` | Normalmente já vem instalado. Se der erro, instalar o *Microsoft Visual C++ Redistributable* | Normalmente já vem instalado |
| **Docker** | Docker Desktop | Docker Desktop (com WSL2) | Docker Engine |
| **Kubernetes local** (só na semana 2) | `brew install kind kubectl` | `winget install Kubernetes.kind` e `winget install Kubernetes.kubectl` | Seguir a [página do kind](https://kind.sigs.k8s.io/docs/user/quick-start/#installation) e a do [kubectl](https://kubernetes.io/docs/tasks/tools/) |
| **Git + GitHub** | `brew install git gh` | Git for Windows + GitHub CLI | `git` + `gh` pelo gerenciador de pacotes |

Para conferir o Kubernetes: `kind version` e `kubectl version --client`.

### Baixar o projeto e testar

```bash
git clone https://github.com/TRosetti/coupon-acceptance-prediction.git
cd coupon-acceptance-prediction
uv sync
uv run python -c "import xgboost, sklearn, pandas; print('OK')"
```

Se o git desse PC ainda não estiver configurado (no midterm já foi):

```bash
git config --global user.name "Thiago Rosetti Miranda"
git config --global user.email "105075815+TRosetti@users.noreply.github.com"
gh auth login
```

### Abrir o notebook

`uv run jupyter notebook`, e criar o `notebook.ipynb` na raiz do projeto. Outra opção: abrir a pasta no VS Code e escolher o kernel do `.venv`.

> Se eu trabalhar nos dois PCs, rodar `git pull` antes de começar.

---

## Armadilhas do meu dataset

Conferi tudo isto no arquivo em 9/12:

1. **A coluna `car` está 99% vazia** (12.576 de 12.684 linhas). Remover.
2. **Cinco colunas de frequência têm algumas linhas vazias:** `Bar` (107), `CoffeeHouse` (217), `CarryAway` (151), `RestaurantLessThan20` (130) e `Restaurant20To50` (189). Preencher com `'unknown'` e registrar a decisão no notebook.
3. **Duas colunas não trazem informação:** `toCoupon_GEQ5min` é sempre 1, e `direction_opp` é exatamente `1 - direction_same`. Remover as duas.
4. **Há 74 linhas duplicadas.** Decidir se removo e registrar a decisão no notebook.
5. **Quase tudo é texto, até o que parece número:** idade (`below21`, `21`, …, `50plus`), faixas de renda e frequências (`never`, `less1`, `1~3`, `4~8`, `gt8`). Tratar como categorias no one-hot. Converter as frequências em números ordenados (0 a 4) é um extra opcional.
6. **pandas 3, de novo:** `df.dtypes == 'object'` volta vazio, porque os textos são `str`. Escrever as listas de colunas à mão, como no midterm.
7. **O alvo é equilibrado:** 57% aceitam. A acurácia não engana tanto quanto no midterm, mas o critério principal continua sendo **ROC AUC**. Comparar com um modelo bobo.
8. **A coluna `passanger` vem com erro de digitação no original.** Posso renomear para `passenger`, mas o mesmo nome tem de valer no notebook, no `train.py`, no `predict.py` e no `test.py`.
9. **Cada pessoa respondeu vários cenários da pesquisa** (feita no Mechanical Turk) e não há coluna que identifique a pessoa. Na divisão aleatória, a mesma pessoa cai no treino e no teste, então a AUC fica um pouco otimista. Basta citar isso no README como limitação.
10. **Primeira pista para a EDA:** o tipo de cupom pesa muito. As taxas de aceite são: *Carry out & Take away* 73,5%, *Restaurant(<20)* 70,7%, *Coffee House* 49,9%, *Restaurant(20-50)* 44,1% e *Bar* 41,0%.

---

## Semana 1: dados e modelos

### Qui 10/12: problema e preparação

- [ ] Fazer a seção 0 (preparar o PC e abrir o notebook)
- [ ] Escrever em inglês, na seção *Problem description* do README, de 3 a 5 frases: um app (de navegação, delivery ou fidelidade) mostra cupons de lugares próximos a motoristas; o modelo prevê se a pessoa aceita o cupom naquele contexto; o app mostra cupons só quando a chance é boa, desperdiçando menos cupons e mandando menos notificação chata. Usar um enquadramento genérico, sem dados nem números internos do meu trabalho.
- [ ] Notebook: aplicar as armadilhas 1 a 4, dividir em treino, validação e teste (60/20/20, `random_state=1`)
- [ ] Commit e push

### Sex 11/12: EDA

- [ ] Distribuição de `Y` e valores de cada coluna (armadilha 5)
- [ ] Taxa de aceite por categoria, começando por `coupon`, `destination`, `passanger`, `time` e `expiration`
- [ ] Informação mútua das categóricas
- [ ] **Escrever 1 ou 2 frases de conclusão depois de cada gráfico.** É isso que vale 2 pontos na EDA em vez de 1.
- [ ] Commit e push

### Sáb 12/12: modelo de base e árvore

- [ ] One-hot com `DictVectorizer`
- [ ] Regressão logística, escolhendo o `C` com validação cruzada (`KFold`)
- [ ] ROC AUC na validação, comparada com o modelo bobo
- [ ] Árvore de decisão, ajustando `max_depth` e `min_samples_leaf`
- [ ] Commit e push

### Dom 13/12: random forest, XGBoost e escolha

**Se precisar relembrar:** [ML 6](https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/main/06-trees), aulas 6.6 a 6.9.

- [ ] Random forest, ajustando `n_estimators`, `max_depth` e `min_samples_leaf`
- [ ] XGBoost, ajustando `eta`, `max_depth` e `min_child_weight`
- [ ] Tabela com a AUC de validação dos 4 modelos, e escolha do melhor
- [ ] Retreinar com treino e validação juntos e medir no teste
- [ ] Gráfico de importância das features
- [ ] Commit e push. **Com o notebook fechado, são até 7 dos 16 pontos.**

---

## Semana 2: serviço, Docker e Kubernetes

### Seg 14/12 (opcional): lição de casa do módulo 10

Vence hoje às 23:00 UTC. Não conta para o certificado, mas é exatamente o treino de `kind` que vou usar no capstone: [lição de casa 10](https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/main/cohorts/2026/homework/10-kubernetes/homework.md).

### Ter 15/12: scripts

- [ ] `train.py`: lê o CSV, prepara os dados, treina o modelo final (pipeline `DictVectorizer` + modelo) e salva `model.bin`
- [ ] `predict.py`: FastAPI na porta 9696, com `/predict` e validação da entrada com Pydantic. Usar `Literal` para as categorias, para que um valor desconhecido volte com erro 422.
- [ ] **Também um endpoint `GET /health`** que devolve `{"status": "ok"}`. O Kubernetes usa esse endpoint para saber se o serviço está de pé.
- [ ] `test.py`: envia dois cenários de exemplo, um que provavelmente aceita e outro que provavelmente recusa
- [ ] Commit e push

### Qua 16/12: Docker

- [ ] `Dockerfile` com `python:3.12-slim` e uv, depois `docker build -t coupon-prediction:v1 .`, `docker run` e testar
- [ ] `.dockerignore`
- [ ] Preencher no README as seções de treino, serviço e Docker
- [ ] Commit e push

### Qui 17 e Sex 18/12: Kubernetes local com kind (vale +2 pontos)

**Estudar:** o [workshop do ML 10](https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/main/10-kubernetes/workshop) ([vídeo](https://www.youtube.com/live/c_CzCsCnWoU)), só as partes *Create a Kind Cluster*, *Loading Image to Kind* e *Kubernetes Deployment*. Pular a parte de ONNX e a de autoscaling (HPA).

- [ ] `k8s/deployment.yaml` baseado no do workshop: imagem `coupon-prediction:v1`, `imagePullPolicy: Never`, `containerPort: 9696`, e as duas sondas (`livenessProbe` e `readinessProbe`) em `/health` na porta 9696
- [ ] `k8s/service.yaml` do tipo padrão (ClusterIP): `port: 80`, `targetPort: 9696`. Não usar NodePort, porque o próprio workshop avisa que ele não funciona no kind sem configuração extra.
- [ ] Subir e testar:
  ```bash
  kind create cluster --name capstone
  kind load docker-image coupon-prediction:v1 --name capstone
  kubectl apply -f k8s/
  kubectl get pods          # esperar READY 1/1
  kubectl port-forward service/coupon-prediction 9696:80
  uv run python test.py     # em outro terminal
  ```
- [ ] **Print** do `kubectl get pods` e da saída do `test.py`, salvo em `images/`
- [ ] Seção *Deployment* no README com esses comandos e o print
- [ ] Commit e push

### Sáb 19 e Dom 20/12: README e reprodutibilidade

- [ ] Completar o README: problema, dataset (com link e licença), estrutura dos arquivos, resultados (tabela dos 4 modelos e AUC no teste), como rodar (uv, notebook, treino, serviço, Docker, Kubernetes) e *AI usage*
- [ ] Citar a limitação da armadilha 9
- [ ] **Teste de reprodutibilidade:** clonar o repositório numa pasta nova e seguir **só** o README, do `uv sync` ao Kubernetes
- [ ] Commit e push. **Daqui em diante o projeto está pronto.**

---

## Envio

- [ ] De 21/12 em diante, ver se o envio do capstone 1 abriu na plataforma
- [ ] **Enviar o link do repositório e o hash do commit** (`git rev-parse HEAD`)
- [ ] Commits depois do envio **não contam**: os colegas avaliam o commit enviado
- [ ] Prazo máximo: seg 4/1/2027, 23:00 UTC. Não deixar para o último dia, por causa das festas.

## De 5 a 11/1/2027: avaliar 3 projetos

- [ ] A plataforma sorteia 3 projetos depois de 4/1. Separar de 1 a 2h por projeto.
- [ ] A IA pode ajudar a rascunhar, mas preciso ler os projetos de verdade.
- [ ] **Prazo: seg 11/1/2027.** Se eu não avaliar, reprovo.

---

## Se faltar tempo, cortar nesta ordem

1. Kubernetes (-2). Nesse caso, ao menos descrever no README, com o código, como faria o deploy, o que ainda vale 1 ponto.
2. EDA mais extensa (-1)
3. Ajuste de hiperparâmetros (-1)

**Nunca cortar:** Dockerfile, arquivo de dependências e passo a passo no README. São uns 5 pontos fáceis.

## Critérios da avaliação (máximo de 16 pontos)

| Critério | Pts | Para tirar a nota máxima |
|---|---|---|
| Descrição do problema | 2 | Contexto claro: qual é o problema e como a solução é usada |
| EDA | 2 | Faixas de valores, valores faltando, análise do alvo, importância das features |
| Treino de modelos | 3 | Vários modelos (linear e de árvore) com ajuste de parâmetros |
| Notebook → script | 1 | `train.py` |
| Reprodutibilidade | 1 | Dados no repositório e instruções que funcionam |
| Deploy local | 1 | `predict.py` com serviço web |
| Dependências | 2 | `pyproject.toml` + `uv.lock` e o README explicando como instalar |
| Container | 2 | Dockerfile e o README explicando build e run |
| Nuvem | 2 | Código do deploy no Kubernetes (`k8s/`) e print do teste |

---

## Certificado

- O guia da turma no repositório pede **2 projetos aprovados**: midterm + capstone 1, ou capstone 1 + capstone 2. A plataforma fala em passar "um projeto". Como as duas fontes não batem, vou contar com 2.
- **Se o midterm reprovar:** fazer o capstone 2 com um **terceiro projeto, diferente dos outros dois**. Envio até 18/1/2027 e avaliação até 25/1/2027.
- Nenhuma página diz quando o certificado sai. Pela rota midterm + capstone 1, o mais cedo seria depois de 11/1/2027, quando as notas do capstone 1 forem publicadas.
