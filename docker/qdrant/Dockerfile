# Partimos de la imagen oficial
FROM qdrant/qdrant:latest

# Necesitamos ser root para crear usuarios y cambiar permisos
USER root

# 1. Creamos el grupo y usuario (IGUAL QUE EN LOS OTROS DOCKERFILES)
# Usamos IDs fijos para que coincidan con tu host
RUN groupadd -g 987 docker && \
    useradd -u 10004 -g 987 -m -s /bin/bash eviacava

# 2. Configuramos los permisos
# Qdrant guarda todo en /qdrant/storage por defecto.
# Cambiamos el dueño de TODA la carpeta /qdrant para evitar problemas.
RUN chown -R 10004:987 /qdrant

# 3. Cambiamos al usuario
USER eviacava

# El directorio de trabajo original de Qdrant
WORKDIR /qdrant

# Mantenemos el comando de arranque original
CMD ["./qdrant"]
