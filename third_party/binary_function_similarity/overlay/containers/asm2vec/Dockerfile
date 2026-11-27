FROM python:3.8.20-bookworm@sha256:d411270700143fa2683cc8264d9fa5d3279fd3b6afff62ae81ea2f9d070e390c
ENV CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY containers/asm2vec/requirements.lock /tmp/requirements.txt
RUN pip install --no-cache-dir pip==24.0 setuptools==69.5.1 wheel==0.43.0 && pip install --no-cache-dir -r /tmp/requirements.txt
COPY Models/Asm2vec/asm2vec.patch /tmp/asm2vec.patch
RUN git clone https://github.com/RaRe-Technologies/gensim.git /tmp/gensim && cd /tmp/gensim && git checkout e889fa3d45a406cabbc7e180fa9a8ee3f76ac6f0 && patch -s -p0 < /tmp/asm2vec.patch && pip install --no-build-isolation --no-cache-dir /tmp/gensim
COPY Models/Asm2vec/i2v.py Models/Asm2vec/i2v_preprocessing.py Models/Asm2vec/i2v_preprocessing_serial.py /code/
WORKDIR /code
CMD ["python", "i2v.py", "--help"]
