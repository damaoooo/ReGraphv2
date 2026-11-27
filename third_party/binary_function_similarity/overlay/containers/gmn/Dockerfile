FROM python:3.7.17-slim-bullseye@sha256:603879aeff06df23f0d392a19f7ce02aa85e14e6b4d25fd9647b116e0cb93467
ENV CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY containers/gmn/requirements.lock /tmp/requirements.txt
RUN pip install --no-cache-dir pip==23.1.2 setuptools==68.0.0 wheel==0.42.0 && pip install --no-cache-dir -r /tmp/requirements.txt
COPY Models/GGSNN-GMN/NeuralNetwork/gnn.py /code/gnn.py
COPY Models/GGSNN-GMN/NeuralNetwork/core /code/core
COPY Models/GGSNN-GMN/Preprocessing/*.py /preprocessing/
WORKDIR /code
CMD ["python", "gnn.py", "--help"]
