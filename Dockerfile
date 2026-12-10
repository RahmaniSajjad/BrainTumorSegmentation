# CPU verification and tooling image.
#
#   docker build -t single-point-bts:tools .
#   docker run --rm single-point-bts:tools
#
# This image verifies the frozen artifacts and rebuilds the tables. It cannot
# run SAM 2.1 inference. For the GPU pipeline use docker/Dockerfile.gpu.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /repo
COPY . /repo

# Fail the image build if the frozen evidence does not verify.
RUN python3 scripts/verify_results.py && python3 scripts/check_repo.py

CMD ["make", "verify"]
