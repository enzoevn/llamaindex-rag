FROM ollama/ollama

# Crea grupo y usuario con tu UID:GID
RUN groupadd -g 987 docker && \
    useradd -u 10004 -g 987 -m -s /bin/bash eviacava

# Cambia ownership del directorio de ollama
RUN mkdir -p /home/eviacava && \
    chown -R 10004:987 /home/eviacava

USER eviacava
WORKDIR /home/eviacava

ENTRYPOINT ["/bin/ollama"]
CMD ["serve"]
