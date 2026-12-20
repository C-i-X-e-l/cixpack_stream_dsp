# syntax=docker/dockerfile:1

ARG BASE_IMAGE=ghcr.io/c-i-x-e-l/cixel_level_crossfade:2.10.16
ARG MA_VERSION=2.10.16

# Stage 1: Compile zero-dependency 7-band Rust stream DSP cdylib for target arch
FROM rust:1-slim-bookworm AS rust-builder

WORKDIR /src/rust
COPY rust/Cargo.toml ./Cargo.toml
COPY rust/src ./src

RUN cargo test --release -- --skip test_realtime_cpu_budget_48khz_stereo && cargo build --release

# Stage 2: Layer cleanly onto Music Assistant (or cixel_level_crossfade) with zero extra runtime deps
FROM ${BASE_IMAGE}

ARG BASE_IMAGE
ARG MA_VERSION
ARG REPO_URL=https://github.com/C-i-X-e-l/cixpack_stream_dsp
LABEL org.opencontainers.image.title="Music Assistant + cixpack_stream_dsp" \
      org.opencontainers.image.description="7-band HD stream music processor DSP overlay for Music Assistant" \
      org.opencontainers.image.source="${REPO_URL}" \
      org.opencontainers.image.version="${MA_VERSION}"

COPY cixpack_stream_dsp /tmp/cixpack_stream_dsp_pkg/cixpack_stream_dsp
COPY --from=rust-builder /src/rust/target/release/libcixpack_stream_dsp.so \
    /tmp/cixpack_stream_dsp_pkg/cixpack_stream_dsp/native/libcixpack_stream_dsp.so
COPY docker/patch_ma.py /tmp/patch_ma.py

# Remove staging copy BEFORE --verify so verification imports the real site-packages installation
RUN set -eu \
    && SITE_PACKAGES="$("$VIRTUAL_ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && rm -rf "${SITE_PACKAGES}/cixpack_stream_dsp" \
    && cp -r /tmp/cixpack_stream_dsp_pkg/cixpack_stream_dsp "${SITE_PACKAGES}/cixpack_stream_dsp" \
    && rm -rf /tmp/cixpack_stream_dsp_pkg \
    && "$VIRTUAL_ENV/bin/python" /tmp/patch_ma.py "${SITE_PACKAGES}" \
    && "$VIRTUAL_ENV/bin/python" -m compileall -q \
        "${SITE_PACKAGES}/cixpack_stream_dsp" \
        "${SITE_PACKAGES}/music_assistant/controllers/streams/controller.py" \
        "${SITE_PACKAGES}/music_assistant/controllers/streams/audio.py" \
        "${SITE_PACKAGES}/music_assistant/controllers/config/players.py" \
    && "$VIRTUAL_ENV/bin/python" /tmp/patch_ma.py --verify "${SITE_PACKAGES}" \
    && chmod -R a+rX "${SITE_PACKAGES}/cixpack_stream_dsp" \
    && rm -f /tmp/patch_ma.py
