FROM ubuntu:24.04 AS runtime
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 libstdc++6 && \
    mkdir -p /var/lib/rtlsim/evidence
WORKDIR /opt/rtlsim
ENV PYTHONDONTWRITEBYTECODE=1
COPY server.py probe.py DEVICE.md ./
CMD ["python3", "/opt/rtlsim/server.py"]

FROM runtime AS service
COPY --chmod=0555 device/device_vp /opt/rtlsim/device_vp
RUN test -s /opt/rtlsim/device_vp && test -x /opt/rtlsim/device_vp
