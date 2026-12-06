FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/matplotlib KLINE_CACHE_DIR=/app/data/cache
WORKDIR /app
COPY requirements/ /tmp/requirements/
RUN case "$(uname -m)" in \
      x86_64) lock=linux-x86_64 ;; \
      aarch64) lock=linux-aarch64 ;; \
      *) echo 'Unsupported CPU architecture' >&2; exit 1 ;; \
    esac \
    && python -m pip --isolated install --index-url https://pypi.org/simple 'pip==26.2.2' \
    && python -m pip --isolated install --no-cache-dir --index-url https://pypi.org/simple \
       --require-hashes --only-binary=:all: -r "/tmp/requirements/$lock.lock.txt" \
    && python -m pip check
COPY . /app/
RUN groupadd --gid 10001 arl \
    && useradd --uid 10001 --gid 10001 --create-home --no-log-init arl \
    && mkdir -p /app/research_runs /app/logs /app/data /app/strategies /app/backtest_output \
    && chown -R 10001:10001 /app
USER 10001:10001
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8765/api/v1/report', timeout=4).close()"
CMD ["python", "-B", "-m", "uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8765", "--no-access-log"]
