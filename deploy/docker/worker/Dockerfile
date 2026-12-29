# GPUmesh v2.1 worker node container for a second PC (PC-B).
# Build from the repository root:
#   docker build -f deploy/docker/worker/Dockerfile -t gpumesh-worker:2.1 .
#
# The image contains the enrolled worker daemon and the mock worker. It joins
# the Coordinator over mTLS NodeControl (outbound TCP only; no published ports).

FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        libgrpc++-dev \
        libprotobuf-dev \
        libssl-dev \
        protobuf-compiler \
        protobuf-compiler-grpc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

COPY compute-engine/ ./compute-engine/
COPY shared/protobuf/ ./shared/protobuf/

RUN cmake -S compute-engine -B compute-engine/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGPUMESH_BUILD_TESTS=OFF \
        -DGPUMESH_ENABLE_LLAMA_CPP=OFF \
        -DGPUMESH_ENABLE_CUDA=OFF \
        -DGPUMESH_ENABLE_VULKAN=OFF \
        -DGPUMESH_ENABLE_GRPC=ON \
    && cmake --build compute-engine/build \
        --target gpumesh-worker-daemon gpumesh_mock_worker \
        -j "$(nproc)"

FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libgrpc++1.51t64 \
        libprotobuf32t64 \
        libssl3t64 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin gpumesh \
    && mkdir -p /data/identity /run/gpumesh \
    && chown -R gpumesh:gpumesh /data /run/gpumesh

COPY --from=builder /src/compute-engine/build/gpumesh-worker-daemon /usr/local/bin/gpumesh-worker-daemon
COPY --from=builder /src/compute-engine/build/gpumesh_mock_worker /usr/local/bin/gpumesh_mock_worker
COPY deploy/docker/worker/entrypoint.sh /usr/local/bin/gpumesh-worker-entrypoint.sh

# Normalize CRLF in case the build context came from a Windows checkout.
RUN sed -i 's/\r$//' /usr/local/bin/gpumesh-worker-entrypoint.sh \
    && chmod 0755 \
        /usr/local/bin/gpumesh-worker-daemon \
        /usr/local/bin/gpumesh_mock_worker \
        /usr/local/bin/gpumesh-worker-entrypoint.sh

USER gpumesh

WORKDIR /home/gpumesh

ENTRYPOINT ["/usr/local/bin/gpumesh-worker-entrypoint.sh"]
