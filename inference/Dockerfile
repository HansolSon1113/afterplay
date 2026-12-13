# Stage 1: download the pinned E5 files (sha256 verified in download_model.py)
FROM public.ecr.aws/lambda/python:3.12 AS models

ENV HF_HOME=/tmp/huggingface

RUN pip install --no-cache-dir "huggingface_hub>=0.30,<2"

COPY download_model.py /tmp/download_model.py

RUN python /tmp/download_model.py /opt/models/e5 \
    && rm -rf /tmp/huggingface

# Stage 2: fine-tuned category classifier (GitHub release asset, sha256 verified)
FROM public.ecr.aws/lambda/python:3.12 AS ftmodel

COPY download_ft_model.py /tmp/download_ft_model.py

RUN python /tmp/download_ft_model.py /opt/models/ft

# Stage 3: Lambda runtime (no llama.cpp, no Qwen, no sentiment model)
FROM public.ecr.aws/lambda/python:3.12

COPY --from=models /opt/models /opt/models
COPY --from=ftmodel /opt/models/ft /opt/models/ft

COPY requirements.txt ${LAMBDA_TASK_ROOT}/

RUN pip install --no-cache-dir \
    -r ${LAMBDA_TASK_ROOT}/requirements.txt \
    --target ${LAMBDA_TASK_ROOT}

COPY . ${LAMBDA_TASK_ROOT}/

RUN chmod -R a+rX /opt/models

ENV E5_MODEL_DIR=/opt/models/e5
ENV E5_MODEL_FILE=model_int8.onnx
ENV FT_MODEL_DIR=/opt/models/ft
ENV FT_MODEL_FILE=model.onnx
ENV TOKENIZERS_PARALLELISM=false

RUN python -m compileall -q ${LAMBDA_TASK_ROOT}

RUN test -f /opt/models/e5/model_int8.onnx \
    && test -f /opt/models/e5/tokenizer.json \
    && test -f /opt/models/ft/model.onnx \
    && test -f /opt/models/ft/tokenizer.json \
    && test -f ${LAMBDA_TASK_ROOT}/core/classifier/classifier.npz

RUN python -c "import onnxruntime, numpy, tokenizers, pydantic, boto3"

# kiwipiepy is optional: without it keywords fall back to a regex extractor
RUN python -c "from kiwipiepy import Kiwi; Kiwi()" \
    || echo "WARNING: kiwipiepy unavailable - regex keyword fallback will be used"

CMD ["handler.lambda_handler"]
