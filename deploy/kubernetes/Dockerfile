# The Kafka worker of python/examples/kafka_delayed_labels.py as an image.
# Build from the root of the repository:
#
#   docker build -f deploy/kubernetes/Dockerfile -t fugaxml-worker:0.9.0 .
FROM python:3.11-slim

# A wheel in deploy/kubernetes/wheels/ is preferred to the release on PyPI.
COPY deploy/kubernetes/wheels/ /wheels/
RUN pip install --no-cache-dir --find-links /wheels "fugaxml>=0.9" confluent-kafka prometheus-client \
    && useradd --uid 1000 --create-home worker && mkdir /state && chown worker /state

COPY python/examples/kafka_delayed_labels.py python/examples/prometheus_metrics.py /app/
USER 1000
WORKDIR /app
ENV PYTHONUNBUFFERED=1 FUGAXML_RUN_FOREVER=1
EXPOSE 8000
# bootstrap servers, the folder of the state (a volume every replica mounts) and the port of the metrics
ENTRYPOINT ["python", "kafka_delayed_labels.py", "work"]
CMD ["kafka:9092", "/state", "8000"]
