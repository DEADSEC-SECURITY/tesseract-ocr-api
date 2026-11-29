# tesseract-ocr-api
Dockerized OCR microservice with an HTTP API for n8n workflows.

## Run with Docker Compose

Pull the public [container image](https://github.com/users/DEADSEC-SECURITY/packages/container/package/tesseract-ocr-api) and start the OCR service.

```sh
docker compose pull
docker compose up -d
curl --fail http://localhost:8884/health
```

For an existing installation, update the service's `image` in its Compose file
to `ghcr.io/deadsec-security/tesseract-ocr-api:latest` before pulling.

## Container publishing

GitHub Actions publishes the image for Linux amd64 when changes to the image
source or publish workflow land on `main`. It pushes `latest` and the full
commit SHA using the repository's built-in `GITHUB_TOKEN` with package write
permission. Use the commit tag or an image digest for reproducible deployments.
