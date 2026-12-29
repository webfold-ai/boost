# Build matching Linux release binary first with service/build.sh.
FROM debian:trixie-slim
WORKDIR /app
COPY build/boost-api /usr/local/bin/boost-api
COPY run-local.sh ./
USER 1000:1000
ENV WEBFOLD_SERVICE_PRIVATE_NETWORK=1 WEBFOLD_SERVICE_LISTEN=0.0.0.0:8787 WEBFOLD_SERVICE_TOKEN_FILE=/run/secrets/token WEBFOLD_SERVICE_MODEL_FILE=/run/private/training.json WEBFOLD_SERVICE_BINARY=/usr/local/bin/boost-api
EXPOSE 8787
ENTRYPOINT ["sh","/app/run-local.sh"]
