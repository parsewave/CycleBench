FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS reader
RUN apt-get update && apt-get install -y --no-install-recommends g++
WORKDIR /src
COPY kit/vp/harness/main.cpp harness/main.cpp
COPY rtlsim/validate.cpp .
RUN g++ -std=c++17 -O2 -Wall -Wextra -Werror validate.cpp -o /validate

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS service
RUN apt-get update && apt-get install -y --no-install-recommends python3 libstdc++6 libatomic1 && \
    rm -rf /var/lib/apt/lists/* && install -d -o 65534 -g 65534 /var/lib/rtlsim/evidence
WORKDIR /srv
COPY --from=reader /validate /srv/validate
COPY kit/DEVICE.md rtlsim/server.py rtlsim/probe.py /srv/
ENV PYTHONDONTWRITEBYTECODE=1
USER 65534:65534
CMD ["python3", "/srv/server.py"]

FROM service
COPY --chmod=0555 rtlsim/device/device_vp /srv/device_vp
RUN test -s /srv/device_vp && test -x /srv/device_vp
