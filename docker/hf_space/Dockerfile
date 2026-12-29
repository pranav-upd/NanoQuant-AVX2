# NanoQuant Space Dockerfile: AVX2 CPU kernels + Streamlit chat
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir loguru transformers accelerate huggingface_hub \
        safetensors packaging streamlit datasets tqdm

# 2-vCPU free Space
ENV OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    PYTHONPATH=/app/src:/app/src/nanoquant/kernel \
    HF_HOME=/app/.cache/hf

# NanoQuant sources (extension builds at image build time)
COPY src /app/src
RUN cd /app/src/nanoquant/kernel/avx2 \
    && python setup.py build_ext --inplace \
    && cp binary_kernels*.so .. \
    && python -c "import torch; import sys; sys.path[:0]=['/app/src','/app/src/nanoquant/kernel']; import binary_kernels; \
        assert torch._C._dispatch_has_kernel_for_dispatch_key('binary_kernels::nanoquant_dyn_forward','CPU')"

# App + entrypoint (checkpoint downloaded at runtime from the model repo)
COPY app.py /app/app.py
RUN chmod -R 777 /app

WORKDIR /app
EXPOSE 7860
CMD ["streamlit", "run", "/app/app.py", "--server.address", "0.0.0.0", \
     "--server.port", "7860", "--server.headless", "true"]
