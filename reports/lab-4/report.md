# Звіт до лабораторної роботи №4
**Тема:** Побудова end-to-end RAG-системи з гібридним пошуком (Dense + BM25 + RRF), локальною генерацією (Ollama), контрактом цитувань та CLI-інтерфейсом.

---

## 1. Опис реалізованих компонентів

Система реалізована у пакеті `src/lab4_search/` поверх векторного індексу Chroma (`american_novelists`), створеного у Лабораторній роботі №3.

* **Щільний пошук (`src/lab4_search/dense.py` — Завдання 1):**
  Використовує колекцію Chroma з ембедингами `all-MiniLM-L6-v2`, косинусною метрикою (`cosine`) та параметром `hnsw:ef_search=200`. Повертає `top-K` найближчих чанків із рангом, оцінкою подібності (`score`), `chunk_id`, заголовком статті (`title`) та фрагментом тексту.
* **Розріджений пошук BM25 (`src/lab4_search/bm25.py` — Завдання 2):**
  Будує індекс `BM25Okapi` (`rank_bm25`) над усіма чанками корпусу з пакетним зчитуванням батчами по 5 000 записів і кешуванням на диск (`chroma_db/bm25_*.pkl`, відстежується через Git LFS). Забезпечує точний лексичний збіг за ключовими словами та іменами.
* **Гібридний пошук RRF (`src/lab4_search/hybrid.py` — Завдання 3):**
  Об'єднує ранжовані списки `dense_search` і `bm25_search` за формулою Reciprocal Rank Fusion із типовим параметром `k = 60`:
  $$\text{RRF}(d) = \sum_{r \in \text{ranks}(d)} \frac{1}{k + r}$$
  Повертає `top-K` чанків з об'єднаним показником `rrf_score` та збереженими позиціями `dense_rank` і `bm25_rank`.
* **Генерація відповідей через Ollama (`src/lab4_search/generator.py` — Завдання 4):**
  Формує контекстний промпт із `3–5` чанків із явною нумерацією `[1]..[N]`, викликає локальну модель `qwen2.5:3b` через бібліотеку `ollama` та вимагає цитувати джерела у квадратних дужках або відмовлятися від відповіді за браку даних у контексті.
* **Контракт валідації цитувань (`src/lab4_search/contract.py` — Завдання 5):**
  Витягує цитовані номери джерел із відповіді, перевіряє їх належність діапазону `1..N` знайдених чанків та наявність посилань для фактичних відповідей. У разі порушення виконує **1 повторну спробу (`retry`)** з уточнювальною інструкцією; за повторної невдачі повертає безпечне повідомлення про невпевненість (`status: "uncertain"`), зберігаючи `raw_answer`.
* **Єдиний CLI-інтерфейс (`src/lab4_search/cli.py` — Завдання 6):**
  Приймає запит та параметри (`--mode`, `--top-k`, `--rrf-k`, `--max-context-chunks`, `--output-json`, `--json`) і виводить структурований звіт у консоль та/або JSON-файл.

---

## 2. Порівняння ретриверів (Dense vs BM25) та гібридний пошук (RRF, `k = 60`)

### 2.1. Порівняння Dense та BM25 на 4 запитах

| Запит | Dense (`top-5`, лідери за `score`) | BM25 (`top-5`, лідери за BM25 score) | Спостереження |
| :--- | :--- | :--- | :--- |
| `Mark Twain Mississippi river steamboat` | `#1 26517_c0010` (0.6750, Richard Hell), `#2 154450_c0004` (0.6450, Mark Twain), `#3 154450_c0005` (0.6359, Mark Twain) | `#1 154450_c0005` (35.1504, Mark Twain), `#2 154450_c0049` (32.2156, Mark Twain), `#3 154450_c0050` (29.1228, Mark Twain) | Dense на #1 підняв сторонній чанк (`Richard Hell`), тоді як BM25 одразу поставив 5 релевантних чанків про Mark Twain на `#1..#5`. |
| `Ernest Hemingway Lost Generation Paris bullfighting` | `#1 58276477_c0005` (0.5833, Evan Shipman), `#2 9428_c0014` (0.5509, Ernest Hemingway), `#4 9428_c0010` (0.5368) | `#1 9428_c0013` (28.2470, Ernest Hemingway), `#2 9428_c0012` (27.3926, Ernest Hemingway), `#4 12505972_c0019` (25.8901, F. Scott Fitzgerald) | BM25 точніше реагує на терміни `Lost Generation`, `Paris`, `bullfighting`; Dense частково захоплює дотичні біографії. |
| `Edgar Allan Poe gothic short stories raven` | `#1 871693_c0010` (0.5976, Jody Lynn Nye), `#3 9549_c0033` (0.5723, Edgar Allan Poe) | `#1 9549_c0037` (34.2251, Edgar Allan Poe), `#2 9549_c0039` (30.4288, Edgar Allan Poe), `#3 9549_c0038` (30.3591) | За ключовими словами запиту BM25 вивів усі 5 чанків зі статті `Edgar Allan Poe`, а Dense поставив інші статті на #1–#2. |
| `Toni Morrison Beloved Nobel Prize literature` | `#1 43165_c0016` (0.7013, Toni Morrison), `#2 43165_c0042` (0.6926, Toni Morrison) | `#1 43165_c0034` (43.6351, Toni Morrison), `#2 43165_c0016` (43.2560, Toni Morrison) | Обидва методи стабільно знаходять релевантні фрагменти статті `Toni Morrison`, при цьому `43165_c0016` у топі обох індексів. |

### 2.2. Приклади гібридного пошуку RRF (`k = 60`)

* **Запит:** `Mark Twain Mississippi river steamboat`
  * `#1` `154450_c0005` (`rrf=0.032266`, `dense_rank=3`, `bm25_rank=1`, `Mark Twain`)
  * `#2` `154450_c0004` (`rrf=0.031754`, `dense_rank=2`, `bm25_rank=4`, `Mark Twain`)
  * `#3` `26517_c0010` (`rrf=0.031319`, `dense_rank=1`, `bm25_rank=7`, `Richard Hell`)
  * `#4` `154450_c0050` (`rrf=0.031258`, `dense_rank=5`, `bm25_rank=3`, `Mark Twain`)
  * `#5` `154450_c0048` (`rrf=0.031010`, `dense_rank=4`, `bm25_rank=5`, `Mark Twain`)
* **Запит:** `Ernest Hemingway Lost Generation Paris bullfighting`
  * `#1` `9428_c0012` (`rrf=0.031054`, `dense_rank=7`, `bm25_rank=2`, `Ernest Hemingway`)
  * `#2` `9428_c0014` (`rrf=0.030835`, `dense_rank=2`, `bm25_rank=8`, `Ernest Hemingway`)
  * `#3` `12505972_c0019` (`rrf=0.030331`, `dense_rank=8`, `bm25_rank=4`, `F. Scott Fitzgerald`)
  * `#4` `9428_c0009` (`rrf=0.030077`, `dense_rank=6`, `bm25_rank=7`, `Ernest Hemingway`)
  * `#5` `9428_c0010` (`rrf=0.029710`, `dense_rank=4`, `bm25_rank=11`, `Ernest Hemingway`)

---

## 3. Приклади роботи RAG-системи через CLI (6 запитів)

Усі приклади нижче виконано командою `uv run python -m src.lab4_search.cli` у режимі `hybrid` (`rrf_k=60`, модель `qwen2.5:3b`).

1. **Запит `e08` (`--top-k 5 --max-context-chunks 5`):**
   * **Питання:** *Which novel by F. Scott Fitzgerald portrays the American Dream through Jay Gatsby?*
   * **Статус:** `ok` (`attempts=1`, `retried=False`)
   * **Відповідь:** `The Great Gatsby portrays the American Dream through Jay Gatsby [1].`
   * **Цитовані джерела:** `[1] chunk_id=12505972_c0039 | title=F. Scott Fitzgerald`.

2. **Запит `e11` (`--top-k 5 --max-context-chunks 5`):**
   * **Питання:** *How does Kurt Vonnegut's Slaughterhouse-Five treat the bombing of Dresden and time travel?*
   * **Статус:** `ok` (`attempts=1`, `retried=False`)
   * **Відповідь:** Розкриває нелінійну оповідь навколо бомбардування Дрездена та використання подорожей у часі для осмислення впливу подій на персонажів з посиланнями `[1]` та `[2]`.
   * **Цитовані джерела:** `[1] chunk_id=16861_c0021`, `[2] chunk_id=16861_c0022` (`title=Kurt Vonnegut`).

3. **Запит `e12` (`--top-k 5 --max-context-chunks 5`):**
   * **Питання:** *What is the Tralfamadorian view of time in Vonnegut's novel?*
   * **Статус:** `ok` (`attempts=1`, `retried=False`)
   * **Відповідь:** Описує тральфамадорське сприйняття часу як одночасного існування всіх моментів у континуумі з цитатами `[1]` та `[2]`.
   * **Цитовані джерела:** `[1] chunk_id=16861_c0051`, `[2] chunk_id=16861_c0044` (`title=Kurt Vonnegut`).

4. **Запит `e07` (`--top-k 5 --max-context-chunks 5`):**
   * **Питання:** *What is Hemingway's Iceberg Theory of writing?*
   * **Статус:** `ok` (`attempts=1`, `retried=False`)
   * **Відповідь:** Пояснює принцип «теорії айсберга» (опущення частини змісту на користь підтексту, який домислює читач) з посиланнями `[1]` та `[2]`.
   * **Цитовані джерела:** `[1] chunk_id=9428_c0040`, `[2] chunk_id=9428_c0041` (`title=Ernest Hemingway`).

5. **Запит без відповіді в контексті — `unanswerable_hemingway` (`--top-k 5 --max-context-chunks 4`):**
   * **Питання:** *What was Ernest Hemingway's exact blood pressure and cholesterol level in 1954?*
   * **Статус:** `refusal` (`attempts=1`, `retried=False`)
   * **Відповідь:** `The provided context does not contain enough information to answer the question about Ernest Hemingway's exact blood pressure and cholesterol level in 1954 [1].`
   * **Цитовані джерела:** `[1] chunk_id=9428_c0026 | title=Ernest Hemingway`.

6. **Запит поза предметним доменом — `unanswerable_rust` (`--top-k 3 --max-context-chunks 3`):**
   * **Питання:** *How does the Rust borrow checker prevent data races at compile time?*
   * **Статус:** `refusal` (`attempts=1`, `retried=False`)
   * **Відповідь:** `The provided context does not contain enough information to answer the question about how the Rust borrow checker prevents data races at compile time. [1]`
   * **Цитовані джерела:** `[1] chunk_id=16356_c0017 | title=Jerry Pournelle`.


*Примітка щодо поведінки контракту:* під час ранніх запусків (зокрема для запиту про зв'язок Mark Twain із пароплавами на Міссісіпі), коли модель `qwen2.5:3b` згенерувала змістовний текст без квадратних дужок `[1]..[5]`, контракт коректно зафіксував порушення (`missing_citations`), виконав повторну спробу (`attempts=2, retried=True`) і повернув статус `uncertain` із захисним повідомленням.

---

## 4. Аналіз сильних і слабких сторін системи

### Сильні сторони
* **Взаємне підсилення Dense і BM25 через RRF (`k = 60`):** поєднує семантичну близькість із точним лексичним пошуком за власними назвами, термінами та назвами творів.
* **Захист від галюцинацій і неперевірених тверджень:** контракт цитувань та явна інструкція відмови дозволяють системі коректно відмовлятися (`refusal`) або блокувати нецитовані відповіді (`uncertain`), коли в контексті немає потрібних фактів.
* **Відтворюваність і придатність до автоматизації:** єдиний CLI-скрипт формує структурований JSON-вивід із метаданими пошуку, генерації та валідації.

### Слабкі сторони та обмеження
* **Нестабільність форматування цитат у компактної моделі (`qwen2.5:3b`):** мала модель інколи пропускає теги `[1]..[N]` на окремих запитах, що вимагає повторної спроби (`retry`) або переводить відповідь у стан `uncertain`.
* **Затримка холодного запуску (`~45–135 с`):** при кожному окремому запуску CLI завантажується модель ембедингів `all-MiniLM-L6-v2` (а за наявності `retry` виконується два виклики Ollama).


