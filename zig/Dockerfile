# Upstream TensorFold (https://github.com/ashhart/TensorFold) native Zig CUDA engine for DeepSeek-V4.1-Flash-1017
# (mul1 EXL3, TP=2 on DGX Spark sm_121):
#   - tensorfold-dsv41 (rank 0 HTTP server)
#   - tf-dsv41         (rank 1 follower + CLI tools)
#   - tf-dsv41-token-map, tf-dsv41-assets, tf-dsv41-engram-pack, tf-dsv41-weight-pack (asset, Engram & rank-pack generators)
#   - libtfgrammar.so  (xgrammar v0.2.8 for structured output & required tool calls)
#   - tp_mailbox.fatbin (RoCE/TP mailbox kernel for sm_121)
# Built on NVIDIA's PyTorch container, which already ships CUDA 13, nvcc, NCCL, cuBLAS, libibverbs, PyTorch and Triton
# (also used to compile the Triton AOT cubins and RoPE tables during scripts/prepare.sh).
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE}

# Build tools + RDMA providers + ffmpeg/PyAV (for vision sidecar video frame extraction)
RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake make libibverbs1 ibverbs-providers rdma-core ffmpeg \
    && pip install --no-cache-dir av \
    && rm -rf /var/lib/apt/lists/*

ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG ZIG_MIRRORS="https://zig.linus.dev/zig"
RUN ok=0; \
    for base in ${ZIG_MIRRORS} "https://ziglang.org/download/${ZIG_VERSION}"; do \
      url="${base%/}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz"; echo "zig: trying ${url}"; \
      if curl --connect-timeout 20 --max-time 300 --retry 3 --retry-delay 5 --retry-max-time 600 -fsSL -o /tmp/zig.tar.xz "${url}" && \
         echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; then ok=1; break; fi; \
      rm -f /tmp/zig.tar.xz; \
    done; \
    [ "$ok" = 1 ] || { echo "zig ${ZIG_VERSION}: no source served the pinned sha256" >&2; exit 1; }; \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version

ARG SM=121
ARG BUILD_JOBS=0
ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa

# Build TurboJPEG 3.1.4.1 and libwebp 1.6.0 for native JPEG/WebP vision inputs (independent of TensorFold patches)
ARG JPEG_TURBO_VERSION=3.1.4.1
ARG JPEG_TURBO_SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
ARG WEBP_VERSION=1.6.0
ARG WEBP_SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
RUN jobs="${BUILD_JOBS}"; [ "${jobs:-0}" -gt 0 ] 2>/dev/null || jobs="$(nproc)"; \
    mkdir -p /opt/tensorfold/lib /codecs && cd /codecs && \
    curl -fsSL -o jpeg.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${JPEG_TURBO_VERSION}/libjpeg-turbo-${JPEG_TURBO_VERSION}.tar.gz" && \
    echo "${JPEG_TURBO_SHA256}  jpeg.tar.gz" | sha256sum -c - && tar -xzf jpeg.tar.gz && \
    cmake -S "libjpeg-turbo-${JPEG_TURBO_VERSION}" -B jpeg-build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/codecs/jpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF && \
    cmake --build jpeg-build -j"${jobs}" --target install && \
    curl -fsSL -o webp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-${WEBP_VERSION}.tar.gz" && \
    echo "${WEBP_SHA256}  webp.tar.gz" | sha256sum -c - && tar -xzf webp.tar.gz && \
    cmake -S "libwebp-${WEBP_VERSION}" -B webp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_INSTALL_PREFIX=/codecs/webp -DCMAKE_INSTALL_LIBDIR=lib -DWEBP_BUILD_ANIM_UTILS=OFF \
      -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
      -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF && \
    cmake --build webp-build -j"${jobs}" --target install && \
    cp -P /codecs/jpeg-turbo/lib/libturbojpeg.so.0* /codecs/webp/lib/libwebpdecoder.so.3* /opt/tensorfold/lib/ && \
    rm -rf /codecs

# Fetch upstream TensorFold at the pinned commit
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"

# Build libtfgrammar.so (xgrammar v0.2.8) before applying local patches so this layer stays cached across patch edits
RUN --mount=type=cache,id=tf-zig-global,target=/root/.cache/zig \
    --mount=type=cache,id=tf-zig-grammar,target=/tmp/zig-grammar-cache \
    jobs="${BUILD_JOBS}"; [ "${jobs:-0}" -gt 0 ] 2>/dev/null || jobs="$(nproc)"; \
    git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules \
      https://github.com/mlc-ai/xgrammar /deps/xgrammar && \
    test "$(git -C /deps/xgrammar rev-parse HEAD)" = "${XGRAMMAR_COMMIT}" && \
    cd /tensorfold && \
    /opt/zig/zig build grammar -Dxgrammar=/deps/xgrammar -Doptimize=ReleaseFast \
      --cache-dir /tmp/zig-grammar-cache --prefix /grammar -j"${jobs}" && \
    mkdir -p /opt/tensorfold/lib && \
    cp /grammar/native/lib/libtfgrammar.so /opt/tensorfold/lib/ && \
    rm -rf /deps /grammar

# Apply local patches and build tp_mailbox.fatbin + all DeepSeek-V4.1 binaries in one parallel Zig graph
# (BuildKit caches /root/.cache/zig and /tmp/zig-local-cache so unchanged nvcc fatbins and Zig units stay warm)
COPY patches-upstream /opt/tf-patches-upstream
RUN --mount=type=cache,id=tf-zig-global,target=/root/.cache/zig \
    --mount=type=cache,id=tf-zig-local,target=/tmp/zig-local-cache \
    jobs="${BUILD_JOBS}"; [ "${jobs:-0}" -gt 0 ] 2>/dev/null || jobs="$(nproc)"; \
    cd /tensorfold && \
    for p in /opt/tf-patches-upstream/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; done && \
    mkdir -p /opt/tensorfold/share /opt/tensorfold/lib /opt/tensorfold/share/doc/tensorfold && \
    /usr/local/cuda/bin/nvcc -fatbin -O3 -std=c++17 -gencode=arch=compute_${SM},code=sm_${SM} \
      -o /opt/tensorfold/share/tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu && \
    /opt/zig/zig build dsv41-serve dsv41-assets dsv41-engram-pack dsv41-weight-pack \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
      -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin -Dsm=${SM} \
      -Doptimize=ReleaseFast --cache-dir /tmp/zig-local-cache --prefix /opt/tensorfold -j"${jobs}" && \
    test -x /opt/tensorfold/bin/tensorfold-dsv41 && \
    test -x /opt/tensorfold/bin/tf-dsv41 && \
    test -x /opt/tensorfold/bin/tf-dsv41-token-map && \
    test -x /opt/tensorfold/bin/tf-dsv41-assets && \
    test -x /opt/tensorfold/bin/tf-dsv41-engram-pack && \
    test -x /opt/tensorfold/bin/tf-dsv41-weight-pack && \
    for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES; do \
      if [ -e "/tensorfold/$f" ]; then cp -a "/tensorfold/$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done && \
    rm -rf /tensorfold

ARG IMAGE_HASH
LABEL tf.hash=${IMAGE_HASH} tf.engine=zig-dsv41 tf.repo=${TF_REPO} tf.ref=${TF_REF}
ENV PATH=/opt/tensorfold/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/tensorfold/lib:${LD_LIBRARY_PATH}
WORKDIR /workspace
