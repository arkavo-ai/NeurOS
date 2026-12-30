# syntax=docker/dockerfile:1

FROM rust:1-slim-bookworm AS builder
WORKDIR /src

# Cache dependency compilation
COPY Cargo.toml Cargo.lock ./
COPY crates/neuros-isa/Cargo.toml crates/neuros-isa/Cargo.toml
COPY crates/neuros/Cargo.toml crates/neuros/Cargo.toml
RUN mkdir -p crates/neuros-isa/src crates/neuros/src \
    && echo "pub fn _stub() {}" > crates/neuros-isa/src/lib.rs \
    && echo "fn main() {}" > crates/neuros/src/main.rs \
    && cargo build --release --locked --bin neuros \
    && rm -rf crates/neuros-isa/src crates/neuros/src

# Build real workspace binary
COPY crates/ crates/
COPY packs/ packs/
RUN touch crates/neuros-isa/src/lib.rs crates/neuros/src/main.rs \
    && cargo build --release --locked --bin neuros \
    && strip /src/target/release/neuros

FROM debian:bookworm-slim AS runtime
LABEL org.opencontainers.image.source="https://github.com/arkavo-ai/NeurOS"
LABEL org.opencontainers.image.description="NeurOS RAM-native verifier and runtime (--hal virtual / --hal pi5) with Hardware Pack fixtures and Zstd Parquet export."
LABEL org.opencontainers.image.licenses="MIT OR Apache-2.0"

WORKDIR /neuros
COPY --from=builder /src/target/release/neuros /usr/local/bin/neuros
COPY packs/ /neuros/packs/

USER 65532:65532
ENTRYPOINT ["/usr/local/bin/neuros"]
CMD ["--hal", "virtual", "run", "--all", "--packs-dir", "/neuros/packs"]
