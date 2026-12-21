FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS parser
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential python3 ca-certificates cmake curl && rm -rf /var/lib/apt/lists/*
COPY kit/vp/harness/main.cpp /src/main.cpp
RUN g++ -DASSEMBLER_ONLY -std=c++17 -Wall -Wextra -Werror -O2 -static /src/main.cpp -o /validate

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS service
WORKDIR /srv
COPY --from=parser /validate /srv/validate
COPY kit/DEVICE.md /srv/DEVICE.md
COPY rtlsim/server.py rtlsim/probe.py /srv/
RUN install -d -o 65534 -g 65534 -m 0700 /var/lib/rtlsim/evidence
USER 65534:65534
CMD ["python3", "-B", "/srv/server.py"]

FROM service
COPY --chmod=0555 rtlsim/device/device_vp /srv/device_vp
RUN test -s /srv/device_vp && test -x /srv/device_vp
