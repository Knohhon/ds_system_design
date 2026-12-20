FROM python:3.12.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock training.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project && \
    uv pip install --no-deps --default-index https://download.pytorch.org/whl/cpu -c training.lock torch && \
    grep -v "^torch==" training.lock | uv pip install --no-deps -r - && \
    uv pip check
COPY src src
ENV PYTHONPATH=/app/src MPLBACKEND=Agg
ENTRYPOINT ["/app/.venv/bin/python", "-m", "ds_project.training.train"]
