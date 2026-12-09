FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIPECAT_CONFIG=/config/pipecat.yaml
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libsndfile1 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r requirements.txt && python -m pip check
COPY server.py .
COPY default.yaml /config/pipecat.yaml
# Fail the build if the CPU analyzers or bundled model assets are unavailable.
RUN python -c "from server import app, SileroVADAnalyzer, LocalSmartTurnAnalyzerV3; v=SileroVADAnalyzer(sample_rate=16000); v.set_sample_rate(16000); s=LocalSmartTurnAnalyzerV3(sample_rate=16000); s.set_sample_rate(16000)"
RUN useradd --create-home --uid 10001 gateway
USER gateway
EXPOSE 8094
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8094/health',timeout=3)"
ENTRYPOINT ["python","-m","uvicorn","server:app","--host","0.0.0.0","--port","8094","--ws-max-size","1048576"]
