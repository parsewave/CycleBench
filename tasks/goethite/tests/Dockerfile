FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ca-certificates curl python3 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 4 https://codeload.github.com/accellera-official/systemc/tar.gz/refs/tags/3.0.3 -o /tmp/systemc.tar.gz && \
    echo '6b4906fe564c81941b5d57c75ee9b20c44c3f4ead1cf607f38ff7beea9aacce4  /tmp/systemc.tar.gz' | sha256sum -c - && \
    tar -xf /tmp/systemc.tar.gz -C /tmp && \
    cmake -S /tmp/systemc-3.0.3 -B /tmp/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
        -DCMAKE_INSTALL_PREFIX=/opt/systemc -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=ON && \
    cmake --build /tmp/build -j 4 && cmake --install /tmp/build && \
    rm -rf /tmp/systemc.tar.gz /tmp/systemc-3.0.3 /tmp/build
ENV SYSTEMC_HOME=/opt/systemc SC_COPYRIGHT_MESSAGE=DISABLE

FROM toolchain
WORKDIR /tests
COPY . /tests/
RUN chmod 0700 /tests && chmod +x /tests/build.sh /tests/test.sh && \
    test -f /opt/systemc/lib/libsystemc.so.3.0.3
