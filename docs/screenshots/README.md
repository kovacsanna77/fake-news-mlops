# Screenshotok

Ez a mappa tartalmazza a leadáshoz szükséges képernyőfotókat.
A README.md ezekre a fájlnevekre hivatkozik.

## Elvárt képek

- [ ] `mlflow_experiments.png` — MLflow UI, a `fake-news` experiment
      egy tanítási run megnyitva (paraméterek, metrikák)
- [ ] `mlflow_experiments_part2.png` — ugyanaz a run, Artifacts fül,
      a confusion matrix PNG megnyitva
- [ ] `mlflow_registry.png` — MLflow UI, Models fül, a `fake-news-classifier`
      regisztrált modell `champion` aliasszal
- [ ] `swagger_ui.png` — FastAPI Swagger `/docs`, egy `/predict` hívás
      kipróbálva (Request body + Response body látszik)
- [ ] `docker-ps.png` — `docker compose ps` kimenete (vagy Docker Desktop),
      mind a 4 szolgáltatás egészségesen (postgres, mlflow, api, streamlit)
- [ ] `streamlit-ui.png` — Streamlit UI a predict formmal és az Evidently
      drift riport beágyazva

## Hogyan készíts egy képet

1. Indítsd a stacket: `docker compose up --build`
2. Várd meg, hogy az api logjában megjelenjen az
   `Application startup complete.` sor
3. Hívj meg pár predikciót, hogy legyenek az MLflow-ban run-ok
   és a drift-riportban adatok (lásd a gyökér README-t)
4. Ezután készíts képernyőfotót a fenti URL-ekről, és mentsd a
   megfelelő néven ebbe a mappába
