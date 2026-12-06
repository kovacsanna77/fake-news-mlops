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
