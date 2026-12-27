#!/usr/bin/env bash
# Three Kafka brokers (KRaft, each a broker and a controller) in Docker, to try
# the worker against broker failures. Topics are created with three replicas
# and two that must be in sync, so one broker can be away.
#
#   ./kafka_cluster.sh up            # brokers at 127.0.0.1:29092,127.0.0.1:29093,127.0.0.1:29094
#   ./kafka_cluster.sh kill 2        # as a power cut on broker 2
#   ./kafka_cluster.sh start 2
#   ./kafka_cluster.sh down          # removes the containers and their data
#
# Other containers reach the brokers at fx-kafka-1:19092,fx-kafka-2:19092,fx-kafka-3:19092
# on the Docker network "fx-kafka".
set -euo pipefail
IMAGE=${KAFKA_IMAGE:-apache/kafka:latest}
NETWORK=fx-kafka
VOTERS=1@fx-kafka-1:9093,2@fx-kafka-2:9093,3@fx-kafka-3:9093

case "${1:-}" in
up)
    docker network inspect "$NETWORK" >/dev/null 2>&1 || docker network create "$NETWORK" >/dev/null
    for i in 1 2 3; do
        docker run -d --name "fx-kafka-$i" --hostname "fx-kafka-$i" --network "$NETWORK" -p "127.0.0.1:$((29091 + i)):9092" \
            -e KAFKA_NODE_ID="$i" -e KAFKA_PROCESS_ROLES=broker,controller -e CLUSTER_ID=fugaxmlExampleCluster01 \
            -e KAFKA_LISTENERS=INTERNAL://:19092,CONTROLLER://:9093,EXTERNAL://:9092 \
            -e KAFKA_ADVERTISED_LISTENERS="INTERNAL://fx-kafka-$i:19092,EXTERNAL://127.0.0.1:$((29091 + i))" \
            -e KAFKA_LISTENER_SECURITY_PROTOCOL_MAP=INTERNAL:PLAINTEXT,CONTROLLER:PLAINTEXT,EXTERNAL:PLAINTEXT \
            -e KAFKA_INTER_BROKER_LISTENER_NAME=INTERNAL -e KAFKA_CONTROLLER_LISTENER_NAMES=CONTROLLER \
            -e KAFKA_CONTROLLER_QUORUM_VOTERS="$VOTERS" \
            -e KAFKA_DEFAULT_REPLICATION_FACTOR=3 -e KAFKA_MIN_INSYNC_REPLICAS=2 \
            -e KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR=3 -e KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR=3 \
            -e KAFKA_TRANSACTION_STATE_LOG_MIN_ISR=2 -e KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS=0 \
            -e KAFKA_HEAP_OPTS="${KAFKA_HEAP_OPTS:--Xmx384m -Xms384m}" "$IMAGE" >/dev/null
    done
    for _ in $(seq 60); do      # until the three have joined
        joined=$(docker exec fx-kafka-1 /opt/kafka/bin/kafka-broker-api-versions.sh --bootstrap-server fx-kafka-1:19092 2>/dev/null | grep -c "^fx-kafka-" || true)
        [ "$joined" = 3 ] && { echo "brokers at 127.0.0.1:29092,127.0.0.1:29093,127.0.0.1:29094"; exit 0; }
        sleep 2
    done
    echo "the brokers did not start" >&2; exit 1 ;;
kill) docker kill "fx-kafka-$2" >/dev/null ;;
start) docker start "fx-kafka-$2" >/dev/null ;;
down)
    docker rm -f -v fx-kafka-1 fx-kafka-2 fx-kafka-3 >/dev/null 2>&1 || true
    docker network rm "$NETWORK" >/dev/null 2>&1 || true ;;
*) sed -n 2,12p "$0"; exit 2 ;;
esac
