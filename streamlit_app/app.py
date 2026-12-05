"""Thin Streamlit UI: prediction form (calls the API) + Evidently drift report.

All business logic lives in :mod:`fake_news`; this file is a UI shell only.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from fake_news import config
from fake_news.monitoring import (
    build_drift_report_html,
    load_request_log,
    training_drift_frame,
)

API_URL = os.environ.get("FAKE_NEWS_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Fake news classifier", layout="wide")
st.title("Fake news classifier")

# ---------------------------------------------------------------- Predict form

st.header("Predict")
st.caption(f"API: `{API_URL}`")

with st.form("predict_form"):
    text = st.text_area(
        "Paste a news snippet to classify", height=160,
        placeholder="Breaking news: ...",
    )
    submitted = st.form_submit_button("Classify")

if submitted:
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        try:
            response = httpx.post(
                f"{API_URL}/predict", json={"text": text}, timeout=30.0,
            )
            response.raise_for_status()
            body: dict[str, Any] = response.json()
        except httpx.HTTPError as exc:
            st.error(f"API error: {exc}")
        else:
            label = "fake" if body["predicted_label"] == config.FAKE_LABEL else "real"
            st.metric("Predicted label", label.upper())
            st.metric("P(fake)", f"{body['prob_fake']:.3f}")

st.divider()

# ---------------------------------------------------------------- Drift report

st.header("Data drift report")
st.caption(
    "Compares the training distribution (reference) against the recent "
    "/predict requests (current) on text_length, word_count and prob_fake."
)


@st.cache_data(ttl=60)
def _render_drift_html() -> str | None:
    if not config.PROCESSED_DATA_PATH.exists():
        return None
    training_df = pd.read_csv(config.PROCESSED_DATA_PATH)
    reference = training_drift_frame(training_df)
    current = load_request_log(config.REQUEST_LOG_PATH)
    if current.empty:
        return ""
    return build_drift_report_html(reference, current)


html = _render_drift_html()
if html is None:
    st.warning(
        f"Training data not found at `{config.PROCESSED_DATA_PATH}`. "
        "Run `dvc pull && dvc repro` first."
    )
elif html == "":
    st.info(
        f"No requests logged yet at `{config.REQUEST_LOG_PATH}`. "
        "Run a few /predict calls and refresh."
    )
else:
    components.html(html, height=900, scrolling=True)
