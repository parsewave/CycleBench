FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18 AS compiler
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ca-certificates curl python3 && apt-get clean
WORKDIR /src
COPY kit/vp/harness/main.cpp rtlsim/reader.cpp /src/
RUN g++ -std=c++17 -O2 -Wall -Wextra -Werror reader.cpp -o /usr/local/bin/reader

FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18 AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends python3 libstdc++6 && apt-get clean && \
    install -d -o 65534 -g 65534 -m 755 /var/lib/rtlsim/evidence
WORKDIR /srv
COPY --from=compiler /usr/local/bin/reader /srv/reader
COPY rtlsim/DEVICE.md rtlsim/server.py rtlsim/probe.py /srv/
USER 65534:65534
ENTRYPOINT ["python3","-B","/srv/server.py"]

FROM runtime
COPY --chmod=0555 rtlsim/device/device_vp /srv/device_vp
