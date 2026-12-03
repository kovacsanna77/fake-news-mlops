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

```bash
dvc pull      # nyers + feldolgozott adat letöltése
dvc repro     # előfeldolgozás újrafuttatása
```

Címkék: `1 = fake`, `0 = valódi` (az adatból ellenőrizve, a hivatalos leírás fordítva adja meg).
