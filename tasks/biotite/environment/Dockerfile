FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates python3 && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 -b 3.0.3 https://github.com/accellera-official/systemc /tmp/systemc \
 && cmake -S /tmp/systemc -B /tmp/systemc/build -DCMAKE_INSTALL_PREFIX=/opt/systemc -DCMAKE_CXX_STANDARD=17 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
 && cmake --build /tmp/systemc/build -j4 && cmake --install /tmp/systemc/build && rm -rf /tmp/systemc
ENV SYSTEMC_HOME=/opt/systemc
ENV SC_COPYRIGHT_MESSAGE=DISABLE
WORKDIR /app
COPY instruction.md /app/instruction.md
COPY kit/DEVICE.md /app/DEVICE.md
COPY kit/vp /app/vp
COPY rtlsim/probe.py /app/probe.py
ENV PROBE_URL=http://127.0.0.1:8790
