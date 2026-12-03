# Fake news detekció – MLOps projekt

WELFake adathalmazon tanított fake news osztályozó MLflow-val, FastAPI-val, Evidently-vel, Streamlittel és Dockerrel.

## Fejlesztői környezet

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
pre-commit install --hook-type pre-commit --hook-type pre-push
```

## Adat (DVC)

A nyers adatot (`data/raw/WELFake_Dataset.csv`) DVC verziózza. Jelenleg a remote **helyi**,
`localstore` néven, a `~/dvc-storage/fake-news-mlops` mappára mutat
(eredetileg DagsHub-remote volt tervben, de a belépés után 500-as hibát adott —
ha később működik, külön `feature/dagshub-remote` branchen állunk át rá).

```bash
dvc pull      # nyers + feldolgozott adat letöltése a remote-ról
dvc repro     # előfeldolgozás újrafuttatása
```

Címkék: `1 = fake`, `0 = valódi` (az adatból ellenőrizve, a hivatalos leírás fordítva adja meg).
