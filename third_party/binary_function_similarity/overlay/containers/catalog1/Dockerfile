FROM python:3.8.20-bookworm@sha256:d411270700143fa2683cc8264d9fa5d3279fd3b6afff62ae81ea2f9d070e390c
ENV CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY Models/Catalog1/catalog1 /code/catalog1
RUN make -C /code/catalog1 -j 1
WORKDIR /code
CMD ["python", "-c", "from catalog1.catalog_fast import sign; print(sign(b'abcd',128))"]
