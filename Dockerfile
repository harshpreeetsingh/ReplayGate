FROM ollama/ollama:0.40.22 AS inference
FROM python:3.12-slim
COPY --from=inference /usr/bin/ollama /usr/bin/ollama
COPY --from=inference /usr/lib/ollama /usr/lib/ollama
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m -u 1000 runner
ENV HOME=/home/runner OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=2 OLLAMA_NO_CLOUD=1 PYTHONDONTWRITEBYTECODE=1
USER runner
RUN sh -ec 'ollama serve & pid=$!; trap "kill $pid" EXIT; sleep 3; ollama pull qwen2.5:0.5b'
COPY main.py ship.py index.html start.sh ./
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=6s --retries=3 CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','7860')+'/readyz',timeout=5)"
CMD ["sh","start.sh"]
