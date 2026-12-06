# Fake news detekció — MLOps projekt

Egyetemi MLOps féléves feladat. WELFake adathalmazon tanított fake news
osztályozó, teljes MLOps csővezetékkel: DVC verziózás, MLflow tracking +
Model Registry champion/challenger logikával, FastAPI REST szerviz,
Evidently drift riport, Streamlit UI, Docker Compose, GitHub Actions CI.

> A modell jósága nem fő szempont; a cél a folyamat, az automatizálás és a
> kódminőség. Minden logika az `src/fake_news/` csomagban van, 100% teszt
> coverage (`src/` és `tests/` együtt), pyright strict mód, flake8, pre-commit
> és CI minden PR-on.

## Adat

**WELFake** — kb. 72 000 angol nyelvű hírszöveg bináris címkével
(`1 = fake`, `0 = valódi`). A hivatalos leírás fordítva adja meg
a címkéket — az adatból ellenőrizve a fenti sorrend a helyes.

- A nyers CSV (`data/raw/WELFake_Dataset.csv`, ~234 MB) **DVC-ben** van
  verziózva, nem a gitben.
- DVC remote: **helyi** `localstore`, útvonal: `~/dvc-storage/fake-news-mlops`.
  Eredetileg DagsHub-remote lett volna, de a belépés után 500-as hibát adott,
  ezért átváltottam helyi tárolóra (ha a DagsHub később elérhető, egy
  `feature/dagshub-remote` branchen lehet átállni).
- Előfeldolgozás: `src/fake_news/data.py` (DVC stage `dvc.yaml`):
  - `title + ". " + text` összefűzés (NaN-eket kezel)
  - üres szövegek eldobása
  - duplikátumok eldobása (szöveg szerint)
  - csak a `{0, 1}` címkék maradnak
  - kimenet: `data/processed/welfake_clean.csv` (~63 700 sor, 2 oszlop:
    `text`, `label`)

```bash
dvc pull      # adat letöltése a remote-ról
dvc repro     # az előfeldolgozás újrafuttatása (ha változott)
```

## Architektúra

A `docker compose up` öt szolgáltatást indít egyetlen hálózaton:

| Service | Port (host) | Kép | Szerep |
|---|---|---|---|
| `postgres` | — | `postgres:16-alpine` | MLflow backend store |
| `mlflow` | 5001 → 5000 | saját (`docker/Dockerfile.mlflow`) | Tracking szerver + Model Registry |
| `api` | 8000 | saját (`docker/Dockerfile.api`) | FastAPI szerviz (`/health`, `/predict`, `/train`, `/reload`) |
| `streamlit` | 8501 | saját (`docker/Dockerfile.streamlit`) | Predict UI + Evidently drift riport |
| artifact volume | — | — | `mlflow-artifacts` named volume |

- Az `api` a startup `lifespan` hook-jából **automatikusan tanít** egy modellt,
  ha még nincs champion a registry-ben (így az első `/predict` azonnal használható).
- A `/predict` minden hívást a volume-ra mentett **`data/logs/requests.jsonl`**
  fájlba logol (időbélyeg, szöveghossz, szószám, `prob_fake`, címke), és
  ezen kívül egy külön MLflow runbe is bejegyzi az `inference` experimentbe.
- A Streamlit app a predikcióhoz a FastAPI-t hívja HTTP-n (`httpx`), a drift
  riportot pedig közvetlenül a `src/fake_news/monitoring.py`-ból.

**Indítás:**
```bash
docker compose up --build
# API Swagger:  http://localhost:8000/docs
# Streamlit UI: http://localhost:8501
# MLflow UI:    http://localhost:5001
```

![docker compose ps](docs/screenshots/docker-ps.png)

## REST API

A FastAPI szerviz (`src/fake_news/api.py`) a következő endpointokat adja.
Swagger UI: **http://localhost:8000/docs**.

| Metódus | Útvonal | Leírás |
|---|---|---|
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`) |
| `POST` | `/predict` | Egy szöveg osztályozása a champion modellel |
| `POST` | `/train` | Új modell tanítása + regisztráció (opcionális champion promotion) |
| `POST` | `/reload` | A memóriabeli modell-cache törlése (következő predict friss modellt tölt) |

### `/predict` — példa curl-lel

```bash
curl -sX POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Breaking fake conspiracy about the election exposed!"}'
```

Válasz:
```json
{"prob_fake": 0.984, "predicted_label": 1}
```

Minden predikcióra:
- **egy sor** a `data/logs/requests.jsonl` fájlban (timestamp, text_length,
  word_count, prob_fake, predicted_label) — ez táplálja az Evidently drift riportot
- **egy új MLflow run** a `fake-news-inference` experimentben, az
  `inference.json` artifact-tal

![Swagger UI /predict](docs/screenshots/swagger_ui.png)

### `/train` — példa

```bash
curl -sX POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"test_size": 0.2, "max_features": 10000, "random_state": 42}'
```

A `/train` betölti a `data/processed/welfake_clean.csv`-t, meghívja a
`src/fake_news/model.py`-ban lévő `train()` függvényt, majd a
`src/fake_news/registry.py`-ban lévő champion/challenger logikát — lásd
az MLflow szekciót.

## Modell és MLflow

**Pipeline:** sklearn `Pipeline` — `TfidfVectorizer → LogisticRegression`
(`src/fake_news/model.py`). Az egész pipeline egy MLflow modell
(`mlflow.sklearn.log_model`), tehát a predikció nyers szöveget vesz
inputként. Ez a választás szándékos: CPU-n, Docker-ben ~1-2 perc alatt
tanul, így a champion/challenger csere egy `/train` hívással demózható.

### Tracking

Minden `/train` hívás egy MLflow run a `fake-news` experimentben, benne:

- **paraméterek:** `test_size`, `max_features`, `ngram_range`,
  `c_regularization`, `random_state`
- **metrikák:** `accuracy`, `precision`, `recall`, `f1`
- **artifactok:** `confusion_matrix.png`, `confusion_matrix.json`,
  `dataset.json` (train/test méret, címke-eloszlás), és maga a sklearn modell

![MLflow run — paraméterek és metrikák](docs/screenshots/mlflow_experiments.png)

![MLflow run — confusion matrix artifact](docs/screenshots/mlflow_experiments_part2.png)

### Model Registry és champion/challenger

A regisztrált modell neve: **`fake-news-classifier`**. A champion a
`@champion` aliasszal van megjelölve; a `/predict` mindig a
`models:/fake-news-classifier@champion` URI-t tölti be.

A `/train` minden új modellt regisztrál a registry-be egy új
verziószámmal, de a `@champion` aliast **csak akkor** teszi át, ha az új
modell validációs **F1 szigorúan nagyobb**, mint a jelenlegi championé
(egyenlőség esetén marad a jelenlegi). Így automatikusan nem romolhat a
produkciós modell minősége — ez a feladat egyik fő célja.

![Model Registry — champion alias](docs/screenshots/mlflow_registry.png)

## Monitoring: Evidently + Streamlit

A `src/fake_news/monitoring.py` egy **Evidently 0.7+** drift riportot épít,
összehasonlítva:

- **referencia:** a tanítóhalmaz (`data/processed/welfake_clean.csv`)
  származtatott numerikus leírói — `text_length`, `word_count`, `prob_fake`
  (ez utóbbi a címkéből, mint referencia-eloszlás)
- **aktuális:** a `data/logs/requests.jsonl`-ben loggolt éles predikciós
  kérések ugyanezekre a mezőkre

A Streamlit UI (`streamlit_app/app.py`) vékony réteg: predikciós űrlap
HTTP-n át az API-ra, plusz az Evidently HTML riport beágyazva. A riport
cache-elt (`@st.cache_data(ttl=60)`), újratöltéskor friss adatokkal fut.

![Streamlit UI — predict + drift report](docs/screenshots/streamlit-ui.png)

## Fejlesztői környezet

Lokális fejlesztéshez a projekt venv-je használatos (a `conda base`
**ne legyen aktív**):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
pre-commit install --hook-type pre-commit --hook-type pre-push
```

### Minőségi ellenőrzések

Minden commit előtt (és a CI-ban is) lefut:

```bash
pytest                         # 58 teszt, 100% coverage (src + tests), min 95% a küszöb
flake8 src tests               # PEP8, max-line-length=120
pyright                        # strict mód, csak src/
pre-commit run --all-files     # a fenti három + trailing whitespace / EOF / YAML
```

A CI (`.github/workflows/ci.yml`) két jobot futtat minden PR-on:

- **quality** — pre-commit + pytest
- **docker-build** — mindkét Dockerfile (`api`, `mlflow`) + a `streamlit`
  build-je (BuildKit-tel, cache-elve, push nélkül)

### Git workflow

Minden feature külön branchen, Conventional Commits üzenetekkel, a `main`
branch védett (csak PR-on keresztül mergelhető). A teljes `git log`
tükrözi a lépéseket:

```
feature/project-setup     -> csomagváz, lint, pre-commit, CI
feature/data-versioning   -> DVC init, nyers adat, helyi remote
feature/data-preprocessing-> config + data.py + DVC stage
feature/model-training    -> sklearn Pipeline + MLflow tracking
feature/model-registry    -> champion/challenger logika
feature/rest-api          -> FastAPI + inference log
feature/docker            -> Dockerfile-ok, compose, CI docker build
feature/monitoring        -> Evidently drift + Streamlit UI
feature/docs              -> README, screenshotok
```

## Eltérések és indoklásuk

A projekt néhány ponton eltér a tervezett setup-tól — mindegyik szándékos,
az ok minden esetben dokumentált vagy a kódban (comment), vagy itt:

- **TF-IDF + LogReg modell (nem Transformer).** CPU-n Docker-ben 1-2 perc
  alatt tanul, így a `/train` endpointtal a champion/challenger csere
  interaktívan demózható. A feladat kiírása szerint a modell jósága
  másodlagos.
- **MLflow Recipes nincs használva.** A 3.x már nem szállítja a Recipes
  modult; ebben a projektben a "pipeline" = a saját `train()` függvény
  (`src/fake_news/model.py`) + a sklearn `Pipeline`. A tracking és a
  registry a Recipes nélkül is minden követelményt teljesít.
- **DVC remote: helyi, nem DagsHub.** Eredetileg DagsHub-remote volt
  tervben, de a belépés után 500-as hibát adott. Átváltottam `localstore`
  helyi remote-ra (`~/dvc-storage/fake-news-mlops`). Ha a DagsHub javul,
  egy `feature/dagshub-remote` branchen át lehet állni.
- **`pandas==2.2.3` (nem a legfrissebb 3.x).** Az Evidently 0.7.23 még
  `pandas 2.x`-re van tervezve (a 3.x-ben megszűnt
  `infer_dtype_from_object` importot használ). A 2.2.3 mindent kielégít,
  amit a projekt használ.
- **Docker image-ek `python:3.12-slim`** (nem 3.14). A `psycopg2-binary`
  és a `pandas==2.2.3` publikált wheel-jei 3.12-re elérhetőek, 3.14-re
  még nem minden Linux/arm64 kombinációra. 3.12-vel minden dep wheel-ből
  települ, nem kell C toolchain az image-ekbe.
- **MLflow UI port 5001:5000-es remap.** macOS-en a 5000-es portot az
  AirPlay Receiver szolgáltatás foglalja. A konténeren belül a port
  5000 marad (így az api továbbra is `http://mlflow:5000`-et hív), csak
  a host-side publikáció megy 5001-re.
- **MLflow `--allowed-hosts=*`.** A MLflow 3.x FastAPI-alapú szervere
  DNS-rebinding védelmet kapcsol a Host header-re. Egy helyi dev
  compose-ban mind a konténer-service név (`mlflow`), mind a böngészős
  `localhost:5001` kell, ezért wildcard-ot adtam meg (production
  deployhoz szűkíteni kell).
- **Airflow nincs megvalósítva.** Az AGENTS.md ezt opcionális +5%-ként
  jelölte, az időkeret miatt kihagyva.

## MI-használat

A projekt egy részét Claude Code (Anthropic) ágens segítségével
készítettem. Az ágens főként **boilerplate**, konfigurációs és rutin
feladatokat csinált: típusjelölések, pydantic sémák, Docker és
`docker-compose` fájlok, a tesztek vázának felírása, Evidently 0.7+ API
használata, CI-konfig, kisebb hibajavítások. Az ágens egy explicit
utasításfájl (`AGENTS.md`) szerint dolgozott: kis lépésekben,
commit-javaslatokkal, és **minden `git add`, `git commit`, `git push`
az én kezemben volt** — a kódot committálás előtt átnéztem.

A projekt lényegi részeit — a **modelltanítás** (sklearn Pipeline,
TF-IDF + LogReg választás, metrikák, champion/challenger logika), az
**adat-előfeldolgozás** (WELFake tisztítási döntések: címke-ellenőrzés,
title+text fűzés, duplikátum/üres kezelés), az **MLflow** és **FastAPI**
szerviz tervezése és integrációja — én adtam meg és irányítottam, mert
ezekkel korábban már foglalkoztam.

A `git log` és a PR-ek tükrözik a munkafolyamatot: minden feature külön
branchen, Conventional Commits, védett `main` branch, PR + merge commit.

## Screenshotok

A `docs/screenshots/` mappában találhatóak. A képek a futó
`docker compose up` állapotában készültek. Lásd a
[`docs/screenshots/README.md`](docs/screenshots/README.md) fájlt
a kép-listával.
