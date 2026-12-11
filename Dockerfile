#Image that runs the backend ephemerally.
#On our infrastructure it is run on a Hetzner VPS after the end of a trading day with a cron job. Ansible is used to build the docker image and install the cron job on the VPS. See "Deployment" in
#docs/SYSTEM_DESIGN.md and "Running in Docker" in 
#docs/INSTALLATION_AND_EXECUTION.md 


#############################################################
###              BUILDER                                  ###
#############################################################
FROM python:3.13-slim-trixie AS builder

#uv, pinned to an exact version
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /uvx /bin/

#Never download python since we are layering uv's built app into a distroless python image. 
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

#Production dependencies as locked in uv.lock used to keep build consistent. 
COPY pyproject.toml uv.lock ./

#Project itself
COPY README.md ./
COPY config/ ./config/
COPY scripts/ ./scripts/
COPY src/ ./src/

#Install project and dependencies into .venv, no cache so our image isn't bloated by uv's cache. 
RUN uv sync --locked --no-dev --no-cache

#############################################################
###              PRODUCTION                               ###
#############################################################
FROM gcr.io/distroless/python3-debian13:nonroot AS production
WORKDIR /app

#Copy all of our built app into our final image
COPY --from=builder --chown=nonroot:nonroot /app /app

#Ensure python knows where all of our project dependencies live
ENV PYTHONPATH="/app/src:/app/.venv/lib/python3.13/site-packages"

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

CMD ["./scripts/run_optimization_and_time_series.py"]
