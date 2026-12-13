FROM vllm/vllm-openai:v0.6.3
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src src
COPY serve serve
COPY corpus corpus
ENV PYTHONPATH=/app/src VLLM_BASE_URL=http://localhost:8000/v1 USE_RAG=1 GUIDED=1
EXPOSE 8080
ENTRYPOINT ["bash", "serve/start.sh"]
