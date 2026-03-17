# Partimos de la imagen oficial de vLLM con soporte nativo para Qwen3.5
# Esta imagen ya incluye todas las dependencias necesarias (transformers, vLLM nightly, etc.)
FROM vllm/vllm-openai:qwen3_5

# Necesitamos ser root temporalmente para crear el usuario
USER root

# 1. Creamos el grupo y usuario (IGUAL QUE EN OLLAMA/QDRANT)
RUN groupadd -g 987 docker && \
    useradd -u 10004 -g 987 -m -s /bin/bash eviacava

# 2. Preparamos los directorios de caché
# Importante: Como cambiamos de usuario, ya no usará /root/.cache,
# sino /home/eviacava/.cache. Debemos crearlo y darle permisos.
RUN mkdir -p /home/eviacava/.cache/huggingface && \
    chown -R 10004:987 /home/eviacava

# 3. Dar permisos de escritura a flashinfer para el usuario no-root
# Necesario para que flashinfer pueda compilar los kernels Cutlass en runtime
RUN mkdir -p /usr/local/lib/python3.12/dist-packages/flashinfer/data/csrc/nv_internal/tensorrt_llm/cutlass_instantiations && \
    chmod -R 777 /usr/local/lib/python3.12/dist-packages/flashinfer/data/

# 4. Ajustamos variables de entorno para que Python sepa dónde está el HOME
ENV HOME=/home/eviacava
ENV HF_HOME=/home/eviacava/.cache/huggingface

# 5. Cambiamos al usuario
USER eviacava
WORKDIR /home/eviacava

# El entrypoint original de vLLM funciona bien, no hace falta cambiarlo.
# Los comandos del docker-compose se encargarán de arrancar el servidor.
