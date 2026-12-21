FROM ubuntu:24.04 AS toolchain
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential cmake ca-certificates curl python3
RUN curl -fsSL --retry 4 https://codeload.github.com/accellera-official/systemc/tar.gz/refs/tags/3.0.3 -o /tmp/systemc.tar.gz && \
    echo '6b4906fe564c81941b5d57c75ee9b20c44c3f4ead1cf607f38ff7beea9aacce4  /tmp/systemc.tar.gz' | sha256sum -c - && \
    tar -C /tmp -xzf /tmp/systemc.tar.gz && \
    cmake -S /tmp/systemc-3.0.3 -B /tmp/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
        -DCMAKE_INSTALL_PREFIX=/opt/systemc -DCMAKE_INSTALL_LIBDIR=lib && \
    cmake --build /tmp/build -j 4 && cmake --install /tmp/build
ENV SYSTEMC_HOME=/opt/systemc SC_COPYRIGHT_MESSAGE=DISABLE

FROM toolchain AS verifier
WORKDIR /
COPY . /tests/
RUN chmod 0700 /tests /tests/test.sh /tests/build.sh && python3 -I -c "import ctypes; ctypes.CDLL('libseccomp.so.2')" && test -s /tests/device_vp
