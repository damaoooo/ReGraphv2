FROM python:3.8.20-bookworm@sha256:d411270700143fa2683cc8264d9fa5d3279fd3b6afff62ae81ea2f9d070e390c
ENV CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CXXFLAGS=-std=c++17
RUN apt-get update && apt-get install -y --no-install-recommends libboost-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pip==24.0 setuptools==69.5.1 wheel==0.43.0 click==8.1.8
RUN git init /build && cd /build && git remote add origin https://github.com/googleprojectzero/functionsimsearch.git && git fetch --depth 1 origin ec5d9e1224ff915b3dc9e7af19e21e110c25239c && git checkout FETCH_HEAD
COPY Models/functionsimsearch/functionsimsearch.patch /tmp/author.patch
COPY containers/fss/prepare.py /tmp/prepare.py
# The Python API consumes IDA CFGs and does not use Dyninst. Remove only an
# unused Dyninst header; keep every hash algorithm source and author patch.
RUN cd /build && patch -s -p0 < /tmp/author.patch && python /tmp/prepare.py && mkdir -p third_party/json/src third_party/PicoSHA2 && curl -fsSL https://raw.githubusercontent.com/nlohmann/json/v3.1.2/single_include/nlohmann/json.hpp -o third_party/json/src/json.hpp && curl -fsSL https://raw.githubusercontent.com/okdshin/PicoSHA2/161cb3fc4170fa7a3eca9e582cebd27cc4d1fe29/picosha2.h -o third_party/PicoSHA2/picosha2.h && pip install --no-build-isolation --no-cache-dir .
COPY Models/functionsimsearch/fss_simhasher.py /code/fss_simhasher.py
WORKDIR /code
CMD ["python", "fss_simhasher.py", "--help"]
