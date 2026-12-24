# Monte Carlo stock simulator - Python + MPI image (runs on WSL2 Docker Desktop)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# MPICH + headers so mpi4py builds against the system MPI
RUN apt-get update && apt-get install -y --no-install-recommends \
    mpich \
    libmpich-dev \
    build-essential \
    openssh-client \
    openssh-server \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /run/sshd

COPY monte_carlo/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /app
COPY monte_carlo/mc_mpi.py /app/monte_carlo/
COPY individual_stocks_5yr /app/individual_stocks_5yr

WORKDIR /app/monte_carlo

# Default: single-process run (equivalent to serial) on the bundled stock data.
CMD ["mpiexec", "-n", "1", "python3", "mc_mpi.py", "/app/individual_stocks_5yr", "10000", "252", "results_mpi.csv"]

# MPI run example:
#   docker run --rm -v "$(pwd)/monte_carlo:/app/monte_carlo" mc-sim \
#     mpiexec -n 4 python3 mc_mpi.py /app/individual_stocks_5yr 100000 252 results_mpi.csv
