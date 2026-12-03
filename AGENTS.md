# Utasítások a kódoló ágensnek

Ez egy egyetemi MLOps féléves feladat. Egyedül készítem, a határidő **2026.12.06. (vasárnap) 23:59**.
A célod, hogy a projekt minden pontban megfeleljen a lenti követelményeknek. A modell jósága
NEM számít, a folyamat, az automatizálás és a kódminőség igen.

---

## 1. Kemény szabályok (mindig érvényesek)

1. **Gitet csak olvasásra használhatsz.** Futtathatod: `git status`, `git diff`, `git log`, `git branch`.
   **Soha ne futtasd:** `git add`, `git commit`, `git push`, `git merge`, `git rebase`, `git reset`,
   `git checkout -- <fájl>`, `git switch`, `git stash`. A branch-váltást, a stage-elést, a commitot
   és a pusht én csinálom.
2. **Kis lépésekben dolgozz.** Egy lépés = egy commitnyi, összefüggő változás (pl. egy modul, vagy
   egy modul + a tesztje, vagy egy config-fájl). Egy feature branch kb. 4–8 commitból álljon.
3. **Minden lépés végén:**
   1. futtasd: `pytest`, `flake8 src tests`, `pyright`, és ha releváns, `pre-commit run --all-files`;
   2. írd ki a `git status` és a `git diff --stat` kimenetét;
   3. adj egy commit-üzenetet Conventional Commits formátumban
      (`feat:`, `fix:`, `test:`, `ci:`, `docs:`, `build:`, `chore:`, `refactor:`, `style:`, `data:`)
      és a pontos `git add …` parancsot a fájlokkal;
   4. **ÁLLJ MEG, és várd meg, amíg jóváhagyom.**
4. Ha egy feature kész, szólj, hogy jöhet a push + PR + merge, és mondd meg a következő branch nevét.
5. Mindig az aktív venv-ben dolgozz: `source .venv/bin/activate` (a `conda` base ne legyen aktív).
6. Új Python-csomagot csak megkérdezve telepíts. Telepítés után a `requirements.txt` vagy a
   `requirements-dev.txt` fájlba **pontos verzióval** (`==`) kerüljön, így:
   `python -c "from importlib.metadata import version as v; print(f'csomag=={v(\"csomag\")}')"`.
7. Titkot (tokent, jelszót) soha ne írj gitben követett fájlba. A DVC-token a `.dvc/config.local`-ban van.
8. A nyers és a feldolgozott adat **DVC-ben** van, sosem a gitben.
9. Ha bizonytalan vagy, vagy egy döntést nehéz visszacsinálni, kérdezz.

---

## 2. Számszerű minőségi követelmények (a CI-nak ezeket ki kell kényszerítenie)

| Szempont | Követelmény |
|---|---|
| Coverage | **≥ 95%** az `src/` ÉS a `tests/` összes Python-kódjára (`--cov=src --cov=tests`). A le nem futó tesztkód is hiba. |
| `# pragma: no cover`, coverage `omit` | Csak a sor mellé írt indoklással. |
| PEP8 / flake8 | Max. 1% hibás sor az összes Python-kódban; `max-line-length = 120`. `# noqa` csak indoklással. |
| Pyright | Strict mód, csak az `src/` mappára: **0 hiba** (a config a `pyproject.toml`-ban van, ne lazíts rajta). |
| Type hinting | Minden függvényen, paraméteren és visszatérési értéken, a tesztekben is. |
| requirements | Pontos verziók (`==`). |
| Üzleti logika | Minden logika az `src/fake_news/` csomagban legyen. A Streamlit- és az Airflow-kód csak vékony réteg, ami `src`-t hív. |

**Tesztelési elvek:** a tesztek hálózat és futó szerver nélkül fussanak. Az MLflow-hoz `tmp_path` alatti
`sqlite:///…` tracking URI-t használj, kis szintetikus adathalmazt, a FastAPI-hoz `TestClient`-et,
a külső hívásokhoz (pl. az Airflow-ból hívott API) mockot.

---

## 3. A rendszer, amit fel kell építeni

**Adat:** WELFake (`data/raw/WELFake_Dataset.csv`, DVC + **helyi** remote `localstore`,
útvonal: `~/dvc-storage/fake-news-mlops`). Eredetileg DagsHub-remote volt tervben, de a
bejelentkezés után 500-as hibát dobott, ezért egyelőre helyit használunk. Ha a DagsHub később
elérhető, egy külön `feature/dagshub-remote` branchen állunk át rá.
Címkék: **1 = fake, 0 = valódi** (az adatból ellenőrizve, a hivatalos leírás fordítva mondja).
Az előfeldolgozás a `src/fake_news/data.py`-ban van, DVC-stage-ként fut (`dvc repro`), a kimenete
a `data/processed/welfake_clean.csv` (oszlopok: `text`, `label`).

**Modell:** scikit-learn `Pipeline` (TfidfVectorizer → LogisticRegression), hogy CPU-n, Dockerben
1–2 perc alatt tanuljon. Az egész Pipeline egy MLflow-modell (`mlflow.sklearn.log_model`), így a
predikció nyers szöveget kap. (Opcionális, csak ha minden más kész: BiLSTM második modelltípusként.)

**MLflow:**
- tracking: paraméterek, metrikák (accuracy, precision, recall, F1), artifactok (modell, confusion matrix, a tanító-adat leírása);
- Model Registry: `fake-news-classifier` néven, `champion` aliasszal;
- **champion/challenger:** a `/train` új modellt tanít, és csak akkor teszi rá a `champion` aliast, ha a validációs F1 jobb, mint a mostani championé. Így a jóság automatikusan nem csökkenhet (ez a feladat egyik fő célja);
- a `/predict` mindig a `models:/fake-news-classifier@champion` modellt használja;
- az MLflow Recipes nem része a mostani MLflow-nak, a „pipeline” itt a saját tanító-pipeline-unk + a sklearn Pipeline. Ezt a README-ben röviden indokolni kell.

**REST API (FastAPI):** `GET /health`, `POST /train`, `POST /predict`, Swagger a `/docs` címen.
- A `/train` és a `/predict` is mentsen artifactot MLflow-ba (a predict egy „inference” experimentbe, JSON-ként).
- **Minden beérkező kérés és predikció kerüljön logba** (időbélyeg, szöveghossz, szószám, P(fake), predikált címke), egy volume-on lévő fájlba vagy adatbázisba. Ez lesz az Evidently bemenete.

**Monitoring:** Evidently drift-riport a request-log numerikus leíróin (szöveghossz, szószám, P(fake))
a tanítóhalmaz ugyanilyen oszlopaival összevetve. A riport kódja a `src/fake_news/monitoring.py`-ban legyen.
Az Evidently API a 0.7-es verziótól jelentősen megváltozott: a telepített verzió API-ját használd, ne régi példákat.

**Streamlit:** vékony UI. Predikciós form (az API-t hívja), és a megjelenített Evidently-riport.

**Airflow (extra +5%, csak ha marad idő):** egy DAG: drift-riport → ha van drift, meghívja a `/train`-t
→ a champion/challenger dönt. Egyszerű `airflow standalone` konténer elég.

**Docker:** minden szolgáltatás egyetlen `docker compose up` paranccsal induljon:
`postgres` (MLflow backend), `mlflow` (tracking szerver + artifact volume), `api`, `streamlit`,
és opcionálisan `airflow`. A konténerek a szolgáltatásnév alapján érjék el egymást (pl. `http://mlflow:5000`).
Az első induláskor legyen használható modell: például az `api` induláskor tanítson egyet, ha még nincs `champion`.

**CI (GitHub Actions, `.github/workflows/ci.yml`):** a pre-commit hookok (flake8, pyright),
`pytest` coverage-küszöbbel, és **docker build** job az image(ek)re.

---

## 4. Célzott repo-szerkezet

```
src/fake_news/
    __init__.py
    config.py        # útvonalak, oszlopnevek, címkék, env-változók (MLflow URI stb.)
    data.py          # betöltés, tisztítás (kész)
    model.py         # Pipeline építés, tanítás, értékelés
    registry.py      # MLflow registry, champion/challenger
    monitoring.py    # request-log, Evidently-riport
    api.py           # FastAPI app
tests/               # minden modulhoz teszt
streamlit_app/app.py
airflow/dags/retrain_dag.py
docker/              # Dockerfile-ok
docker-compose.yml
docs/screenshots/
dvc.yaml, dvc.lock, data/*.dvc
pyproject.toml, .flake8, .pre-commit-config.yaml
requirements.txt, requirements-dev.txt
README.md, AGENTS.md
```

---

## 5. Sorrend (feature branchek)

Minden branch PR-ral és **merge committal** kerül a `main`-re (a `main` védett, közvetlenül nem lehet rá pusholni).

1. `feature/project-setup`: csomagváz, flake8, pyright, pre-commit, CI *(kész vagy majdnem kész, ellenőrizd)*
2. `feature/data-versioning`: DVC init, nyers adat, DagsHub remote
3. `feature/data-preprocessing`: `config.py`, `data.py`, tesztek, DVC-stage
4. `feature/model-training`: `model.py` + MLflow tracking + tesztek
5. `feature/model-registry`: `registry.py`, champion/challenger + tesztek
6. `feature/rest-api`: FastAPI, request-logolás, MLflow artifactok a predictnél + tesztek
7. `feature/docker`: Dockerfile-ok, `docker-compose.yml`, CI docker build job
8. `feature/monitoring`: Evidently-riport + Streamlit
9. `feature/airflow` (opcionális)
10. `feature/docs`: README véglegesítése, screenshotok helye

**Prioritás, ha szorít az idő:** a 6–7. pontig minden kötelező, és péntek estére `docker compose up`-pal
működnie kell. Utána jön a 8., majd a 10. A 9. és a BiLSTM csak a legvégén.

---

## 6. README (markdown) tartalma a végén

- a projekt célja, az adat, a címkék, az előfeldolgozás;
- architektúra (szolgáltatások, ábra vagy táblázat), és indítás: `docker compose up`;
- az API végpontjai példakéréssel (curl és Swagger);
- MLflow: tracking, registry, champion/challenger működése;
- monitoring: Evidently + Streamlit, a drift-riport bemenete;
- fejlesztés: venv, pre-commit, tesztek, coverage, pyright, CI, DVC (`dvc pull`, `dvc repro`);
- **eltérések és indoklásuk** (pl. TF-IDF + LR a Transformer helyett, MLflow Recipes hiánya);
- **MI-használat:** mire és hogyan használtam (kódgenerálás ágenssel, a commitokat én néztem át és készítettem);
- screenshotok listája a `docs/screenshots/` mappából: MLflow dashboard, REST API (Swagger-teszt),
  futó Docker-konténerek, Streamlit + Evidently-riport, Airflow (ha van).

---

## 7. Az első feladatod

1. Nézd meg a repo állapotát (`git status`, `git log --oneline --graph --all`, `git branch -a`, a fájlok listája).
2. Futtasd le: `pytest`, `flake8 src tests`, `pyright`, `pre-commit run --all-files`.
3. Foglald össze röviden: mi van kész, mi hibás vagy hiányzik az 1. branchből, és mi a következő lépés.
4. Utána ÁLLJ MEG, és várd meg a jóváhagyásomat.
