# Course Discovery Assistant

![Hlavná obrazovka](<showcase/screenshots/Screenshot 2026-07-12 at 18.34.25.png>)

Course Discovery Assistant je portfóliový RAG projekt na vyhľadávanie univerzitných predmetov pomocou prirodzeného jazyka. Používateľ môže zadať dopyt ako napríklad `Chcem sa naučiť SQL a navrhovať databázy` alebo `I want to learn deep learning` a systém vyhľadá relevantné predmety, prípadne nad nimi vygeneruje stručnú odpoveď.

Projekt je postavený tak, aby retrieval fungoval aj bez LLM. LLM vrstva slúži ako vylepšenie pre query rewrite, reranking a answer generation, nie ako podmienka základného vyhľadávania.

**345 predmetov** · **Hybrid BM25 + Vector + RRF** · **Ollama + OpenRouter** · **Recall@5 = 0.551** · **HitRate@5 = 1.000**

## Čo projekt obsahuje

- hybridné vyhľadávanie ako kombináciu `BM25` a `vector search`
- LLM query rewrite prispôsobený osobitne pre BM25 a vector retrieval
- LLM rerank nad kandidátnymi predmetmi
- answer generation nad vybranými predmetmi
- podporu pre `OpenRouter` aj lokálny `Ollama`
- Streamlit UI
- FastAPI endpoint
- retrieval evaluation a answer evaluation workflow

## Ako funguje pipeline

Pipeline spracovania dopytu vyzerá zjednodušene takto:

1. používateľ zadá otázku v prirodzenom jazyku
2. voliteľne sa vykoná query rewrite
3. systém získa kandidátov cez BM25, vector search alebo hybrid
4. pri hybride sa výsledky kombinujú cez `RRF`
5. voliteľne prebehne LLM rerank
6. vyberú sa finálne relevantné predmety
7. voliteľne sa vygeneruje textová odpoveď

Pre hybridné vyhľadávanie bol vytvorený vlastný ensemble retriever. Dôvod bol praktický: bolo potrebné mať presnejšiu kontrolu nad kombinovaním BM25 a vector výsledkov, nad priebehom hybrid retrievalu a nad následným filtrovaním výsledkov, čo dostupná verzia LangChain riešila príliš obmedzene. Výsledky sa preto kombinujú explicitne cez `Reciprocal Rank Fusion (RRF)`.
V praxi bolo dôležité aj to, že BM25 a vector vetva používajú odlišný query rewrite. Jedna verzia dopytu je optimalizovaná pre lexikálne vyhľadávanie a druhá pre embedding retrieval, takže bolo výhodnejšie riadiť hybridnú pipeline explicitne vo vlastnom kóde než cez generický LangChain ensemble.

Ak LLM zlyhá:

- rewrite sa preskočí a použije sa pôvodný dopyt
- rerank sa preskočí a ponechá sa retriever ranking
- answer generation sa preskočí a zobrazia sa iba zoradené predmety

## Architektúra projektu

Najdôležitejšie časti projektu:

- `src/course_assistant/ingestion`
  - načítanie, spracovanie a parsing dát o predmetoch
- `src/course_assistant/indexing`
  - tvorba embeddingov a Chroma indexu
- `src/course_assistant/retrieval`
  - BM25 a vector retrieval
- `src/course_assistant/generation`
  - query rewrite, rerank, answer generation, LLM routing
- `src/course_assistant/pipeline`
  - orchestrace end-to-end odpovede
- `src/course_assistant/ui`
  - Streamlit používateľské rozhranie
- `src/course_assistant/api`
  - jednoduché FastAPI rozhranie
- `src/course_assistant/evaluation`
  - retrieval eval a answer eval workflow
- `data/processed`
  - spracovaný dataset predmetov vo formáte JSONL
- `data/evaluation`
  - eval datasety a výsledky evaluácie

## Použité technológie

- Python
- Streamlit
- FastAPI
- ChromaDB
- LangChain
- sentence-transformers
- Ollama
- OpenRouter
- Pydantic
- requests
- BeautifulSoup
- pandas

## Dáta

Aktuálna verzia projektu pracuje s datasetom predmetov uloženým v:

```bash
data/processed/courses.jsonl
```

Dataset vznikol spracovaním predmetových listov z univerzitného Infolistu FMFI UK. Dáta boli získané scrapingom zdrojových stránok a následne parsované do štruktúrovaného JSONL formátu s metadátami ako kód predmetu, názov, fakulta, stupeň štúdia, kredity, sylabus, prerekvizity či výstupy vzdelávania.

V indexe je momentálne `345` predmetov.

Projekt aktuálne zahŕňa predmety z vybraných magisterských programov FMFI UK:

- Informatika
- Aplikovaná informatika
- Kognitívna veda
- Matematika
- Pravdepodobnosť a matematická štatistika
- Počítačová grafika a geometria
- Ekonomická a finančná matematika a modelovanie

Na embeddingy sa používa model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, pričom rovnaký embedding model sa používa pri indexovaní aj pri query-time vector searchi.
Pri štarte Streamlit aplikácie sa embedding model prednačíta na pozadí, aby sa znížil cold start pri prvom vector alebo hybrid dopyte.

## Lokálne spustenie

### 1. Vytvorenie virtuálneho prostredia

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
```

### 2. Konfigurácia `.env`

Príklad základnej konfigurácie:

```bash
LLM_PROVIDER=ollama
LLM_FALLBACK_PROVIDER=openrouter

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b

OPENROUTER_API_KEY=
OPENROUTER_MODEL=qwen/qwen3-next-80b-a3b-instruct:free
```

Ak používaš lokálny model cez Ollama, musí byť spustený Ollama server a model musí byť stiahnutý, napríklad:

```bash
ollama pull qwen3:8b
ollama serve
```

### 3. Preindexovanie dát

Po prvom clone repozitára je potrebné vybudovať lokálny Chroma index. Bez tohto kroku bude fungovať iba BM25 retrieval, zatiaľ čo `vector` a `hybrid` režim nebudú mať pripravený perzistentný index.

Ak zmeníš dataset alebo embedding model, je potrebné prebudovať vector index:

```bash
PYTHONPATH=src python3 scripts/build_indexes.py
```

## Spustenie aplikácie

### Streamlit UI

```bash
PYTHONPATH=src streamlit run src/course_assistant/ui/app.py
```

### FastAPI

```bash
PYTHONPATH=src uvicorn course_assistant.api.main:app --reload
```

Po spustení API sú dostupné napríklad:

- `GET /health`
- `POST /ask`

## Konfigurácia správania pipeline

V UI je možné nastavovať:

- provider LLM
- zapnutie alebo vypnutie query rewrite
- zapnutie alebo vypnutie reranku
- režim vyhľadávania `BM25 / vector / hybrid`
- počet finálnych zdrojov
- zapnutie answer generation

Predvolené správanie je orientované na lokálnu a stabilnú demo verziu:

- `LLM provider`: Ollama
- `search mode`: hybrid
- `LLM rerank`: zapnutý
- `answer generation`: vypnutá

## Evaluácia

Projekt obsahuje dva eval workflowy.

### Retrieval evaluation

Retrieval eval beží nad kurátorovaným datasetom:

```bash
data/evaluation/retrieval_eval_dataset_30.jsonl
```

Spustenie:

```bash
PYTHONPATH=src python3 -m course_assistant.evaluation.retrieval_eval
```

Ak nie je uvedené inak, výsledky nižšie vznikli pri použití lokálneho modelu `qwen3:8b` cez `Ollama` pre konfigurácie, ktoré zapínajú query rewrite alebo rerank.

Výstupy sa ukladajú do:

- `data/evaluation/results/retrieval_eval_summary.csv`
- `data/evaluation/results/retrieval_eval_details.jsonl`

Výsledky hlavných retrieval konfigurácií:

| Konfigurácia | Recall@5 | Precision@5 | MRR | HitRate@5 |
|---|---:|---:|---:|---:|
| `bm25_baseline` | 0.253 | 0.220 | 0.624 | 0.700 |
| `bm25_rewrite` | 0.348 | 0.300 | 0.697 | 0.767 |
| `hybrid_baseline` | 0.343 | 0.300 | 0.694 | 0.733 |
| `hybrid_rerank` | 0.522 | 0.453 | 0.870 | 0.967 |
| `hybrid_rewrite` | 0.438 | 0.380 | 0.864 | 0.933 |
| `hybrid_rewrite_rerank` | **0.551** | **0.473** | **0.948** | **1.000** |
| `vector_baseline` | 0.488 | 0.420 | 0.918 | 0.967 |
| `vector_rewrite` | 0.509 | 0.433 | 0.868 | 1.000 |

Krátka interpretácia:

- `vector_baseline` bol už sám o sebe silný, čo naznačuje, že embedding retrieval na tomto datasete funguje veľmi dobre aj bez LLM pomoci
- `bm25_rewrite` zlepšil čisté BM25, pretože rewrite pomohol lepšie trafiť slovník a terminológiu predmetových listov
- `hybrid_baseline` bol lepší než čisté BM25, ale stále slabší než čistý vector baseline, takže samotné spojenie dvoch retrieverov ešte nestačilo
- `hybrid_rewrite` ukázal, že query rewrite pomáha obom vetvám hybridu lepšie dostať relevantné predmety medzi top výsledky
- `hybrid_rerank` priniesol výrazný skok, čo znamená, že LLM reranker vedel dobre preusporiadať širší kandidátny set
- `hybrid_rewrite_rerank` dopadol najlepšie, pretože spojil lepší vstup do retrievalu s lepším finálnym zoradením kandidátov

### Answer evaluation

Answer eval je navrhnutý ako praktický manuálny review workflow nad menšou vzorkou dopytov.

Aj answer evaluation v tejto verzii projektu vychádza z behov s modelom `qwen3:8b` cez `Ollama`.

Dataset:

```bash
data/evaluation/answer_eval_dataset_10.jsonl
```

Generovanie review podkladov:

```bash
PYTHONPATH=src python3 -m course_assistant.evaluation.answer_eval
```

Výstupy:

- `data/evaluation/results/answer_eval_review.csv`
- `data/evaluation/results/answer_eval_rubric.md`

Manuálne hodnotené priemery v aktuálnej verzii:

- `Groundedness: 2.0 / 2`
- `Correctness: 1.9 / 2`
- `Coverage: 1.7 / 2`
- `Clarity: 2.0 / 2`

Krátka interpretácia:

- odpovede sú vo všeobecnosti dobre ukotvené v zdrojoch a bývajú zrozumiteľné
- najslabšia zložka je `coverage`, čo je očakávateľné pri menšom lokálnom modeli a pri prípadoch, kde retrieval nevráti všetky dôležité predmety
- answer generation teda funguje slušne, ale sila systému stojí primárne na retrieval vrstve

## Ukážkové dopyty

Príklady dopytov, ktoré si môžeš vyskúšať:

- `Chcem sa naučiť SQL a navrhovať databázy.`
- `Zaujíma ma deep learning.`
- `Chcel by som sa stať dátovým vedcom.`
- `Chcem sa venovať počítačovému videniu a rozpoznávaniu obrazu.`
- `Zaujíma ma konkurentné a distribuované programovanie.`

## Ukážky rozhrania

Nasledujúce screenshoty zobrazujú aplikáciu v lokálnom nastavení s `Ollama` a modelom `qwen3:8b`.

### Hlavná obrazovka

![Hlavná obrazovka](<showcase/screenshots/Screenshot 2026-07-12 at 18.34.25.png>)

### Nastavenia

![Nastavenia](<showcase/screenshots/Screenshot 2026-07-12 at 18.34.47.png>)

### Retrieval výsledky bez answer generation

![Retrieval výsledky](<showcase/screenshots/Screenshot 2026-07-12 at 18.36.23.png>)

### Vygenerovaná odpoveď nad vybranými predmetmi

![Answer generation](<showcase/screenshots/Screenshot 2026-07-12 at 18.38.07.png>)


## Limity projektu

- dataset zatiaľ nepokrýva všetky študijné programy a všetky stupne štúdia
- kvalita answer generation závisí od použitého modelu
- lokálny reranker je stále limitovaný schopnosťami menšieho modelu

## Ďalší rozvoj

Možné ďalšie rozšírenia:

- doplnenie bakalárskych programov
- rozšírenie eval datasetov
- silnejší reranker alebo špecializovaný cross-encoder
- lepšie filtrovanie podľa fakulty, stupňa štúdia a ďalších metadát
- export alebo zdieľanie výsledkov vyhľadávania

## Autor

Tomáš Belák 
