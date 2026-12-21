FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates python3 \
 && git clone -q --depth 1 -b 3.0.3 https://github.com/accellera-official/systemc /tmp/systemc \
 && cmake -S /tmp/systemc -B /tmp/systemc/build -DCMAKE_INSTALL_PREFIX=/opt/systemc -DCMAKE_CXX_STANDARD=17 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
 && cmake --build /tmp/systemc/build -j4 && cmake --install /tmp/systemc/build \
 && rm -rf /tmp/systemc /var/lib/apt/lists/*
RUN install -d -m 0755 /opt/rtlsim/device /var/lib/rtlsim/evidence
COPY rtlsim/server.py /opt/rtlsim/server.py
COPY rtlsim/probe.py /opt/rtlsim/probe.py
COPY rtlsim/DEVICE.md /opt/rtlsim/DEVICE.md
COPY rtlsim/device/device_vp /opt/rtlsim/device/device_vp
RUN chmod 0755 /opt/rtlsim/device/device_vp /opt/rtlsim/server.py /opt/rtlsim/probe.py
ENV LD_LIBRARY_PATH=/opt/systemc/lib
ENV DEVICE_SPEC=/opt/rtlsim/DEVICE.md
ENV DEVICE_BIN=/opt/rtlsim/device/device_vp
ENV EVIDENCE_DIR=/var/lib/rtlsim/evidence
EXPOSE 8790
CMD ["python3", "/opt/rtlsim/server.py"]
