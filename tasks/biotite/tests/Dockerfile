FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential python3 binutils file \
 && mkdir -p /logs /app/vp && rm -rf /var/lib/apt/lists/*
COPY systemc /opt/systemc
COPY . /tests/
RUN chmod 0755 /tests/test.sh /tests/root_harness/build.sh && chmod -R go-rwx /tests/hidden_seed_a /tests/hidden_seed_b /tests/evidence_parts && test -s /tests/simulator/bio_dev && test -s /opt/systemc/lib/libsystemc.so.3.0.3
WORKDIR /tests
ENV SYSTEMC_HOME=/opt/systemc
