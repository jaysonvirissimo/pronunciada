# The local scoring server (docs/SERVER.md) with the speech model inside the image: nothing is
# downloaded when the container starts, and it runs without network access.
#
#   docker build -t pronunciada .
#   docker run --rm -p 127.0.0.1:8765:8765 pronunciada
#   curl localhost:8765/healthz
#
# The server has no authentication. Publish the port on 127.0.0.1 as above, or put a gateway with
# authentication in front of it.
FROM python:3.12-slim AS wheel
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY pronunciada ./pronunciada
RUN pip wheel --no-deps --no-cache-dir -w /wheel .

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PRONUNCIADA_CACHE=/opt/pronunciada

# All ten languages. Sudachi comes in with pyopenjtalk-plus and is never loaded by the package
# (tests/test_ja_no_sudachi.py), so it is removed; the check in the next step fails the build if
# that stops being true.
RUN --mount=type=bind,from=wheel,source=/wheel,target=/wheel \
    pip install "$(ls /wheel/pronunciada-*.whl)[all]" \
 && pip uninstall -y sudachipy sudachidict-core \
 && rm -rf /tmp/*

# The speech model (52 MB, checked against its recorded SHA-256) and the scorer's prepared copy of
# it are stored now, and the Chinese and Japanese text front-ends are loaded once so that a
# missing piece fails the build and not the first request.
RUN python -c "import sys, pronunciada, pronunciada.core as c; pronunciada.Scorer('en'); c.phones_for('今日は良い天気です。', 'ja'); c.phones_for('今天天气很好。', 'zh'); assert 'sudachipy' not in sys.modules" \
 && rm -rf /tmp/* \
 && useradd --system --no-create-home --home-dir /tmp pronunciada \
 && chmod -R a+rX /opt/pronunciada

USER pronunciada
ENV HOME=/tmp
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8765/healthz', timeout=4)"]
ENTRYPOINT ["pronunciada"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8765"]
