ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

LABEL org.opencontainers.image.title="CCare Health Web" \
      org.opencontainers.image.licenses="MIT"

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=8080 \
    CCARE_SYNC_ENABLED=0

COPY requirements.txt ./
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --disable-pip-version-check -r requirements.txt && pip check

COPY app.py config.py LICENSE ./
COPY assets/ ./assets/
COPY backend/ ./backend/
COPY medical_assistant/ ./medical_assistant/
COPY .streamlit/config.toml ./.streamlit/

RUN python -m backend.prepare_streamlit_frontend \
    && groupadd --gid 10001 ccare \
    && useradd --uid 10001 --gid ccare --create-home ccare \
    && install -d -o ccare -g ccare /app/runtime
USER ccare
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request as u; u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:'+os.environ['PORT']+'/_stcore/health',timeout=3).close()"]
CMD ["python", "-m", "backend.web_entrypoint"]
