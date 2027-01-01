# The picture step's harness image (make pictures-check): the runtime base and libvips line of Dockerfile.api, plus
# the test tools. The build needs the network once; the harness itself runs with none.
FROM python:3.12.16-slim
RUN apt-get update && apt-get install -y --no-install-recommends libvips && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pyvips==2.2.3 pillow==13.0.0 numpy pytest==9.0.3 pytest-cov==7.0.0 pytest-timeout==2.4.0
WORKDIR /src
ENV PYTHONPATH=/src PYTHONDONTWRITEBYTECODE=1 COVERAGE_FILE=/tmp/.coverage
USER 65534:65534
CMD ["python", "-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider", \
     "--cov=app.pictures", "--cov-branch", "--cov-report=term-missing", "--cov-fail-under=100", \
     "tests/test_picture_step.py", "tests/test_picture_seal.py", "tests/test_picture_confinement.py", \
     "tests/test_picture_decoder.py"]
