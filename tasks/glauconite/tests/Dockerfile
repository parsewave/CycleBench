FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS toolchain
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential python3 ca-certificates cmake curl && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 4 https://codeload.github.com/accellera-official/systemc/tar.gz/refs/tags/3.0.3 -o /tmp/systemc.tar.gz && \
    echo '6b4906fe564c81941b5d57c75ee9b20c44c3f4ead1cf607f38ff7beea9aacce4  /tmp/systemc.tar.gz' | sha256sum -c - && \
    mkdir /tmp/src && tar xzf /tmp/systemc.tar.gz --strip-components=1 -C /tmp/src && \
    cmake -S /tmp/src -B /tmp/build -DCMAKE_CXX_STANDARD=17 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/systemc -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=ON && \
    cmake --build /tmp/build -j 4 && cmake --install /tmp/build
ENV SYSTEMC_HOME=/opt/systemc SC_COPYRIGHT_MESSAGE=DISABLE
WORKDIR /tests
COPY . /tests/
RUN chmod 0700 /tests && chmod 0700 /tests/test.sh /tests/build.sh /tests/device_vp && \
    test -f /tests/harness/main.cpp && test -f /tests/hidden_seed_a/manifest.json && \
    test -f /opt/systemc/lib/libsystemc.so
