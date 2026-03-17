FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# Instalar Python 3.11
RUN apt-get update && apt-get install -y \
   python3.11 \
   python3.11-venv \
   python3.11-dev \
   git \
   curl \
   && ln -s /usr/bin/python3.11 /usr/bin/python \
   && rm -rf /var/lib/apt/lists/*

# --- CONFIGURACIÓN DE USUARIO ---
RUN groupadd -g 987 docker && \
   useradd -u 10004 -g 987 -m -s /bin/bash eviacava

# Creamos directorios y asignamos permisos
RUN mkdir -p /home/eviacava/phd/llamaindex-rag && \
   mkdir -p /home/eviacava/.cache && \
   mkdir -p /opt/venv && \
   chown -R 10004:987 /home/eviacava && \
   chown -R 10004:987 /opt/venv

# --- CAMBIO DE USUARIO ---
USER eviacava

# Instalamos uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# --- CORRECCIÓN DEL PATH ---
ENV PATH="/home/eviacava/.local/bin:$PATH"

# Establecemos el directorio de trabajo
WORKDIR /home/eviacava/phd/llamaindex-rag

# ✅ CREAMOS EL VENV EN /opt/venv (fuera del directorio montado)
RUN uv venv /opt/venv

# ✅ Agregamos el venv de /opt al PATH
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Copiamos dependencias
COPY --chown=eviacava:docker pyproject.toml uv.lock ./

# Instalamos deps en el venv de /opt
RUN uv pip install -r pyproject.toml

# El CMD ya no es necesario porque docker-compose lo sobrescribe
CMD ["tail", "-f", "/dev/null"]
