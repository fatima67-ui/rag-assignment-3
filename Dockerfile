FROM python:3.12-slim
WORKDIR /app
COPY src/ src/
COPY docs/ docs/
COPY smoke.py .
USER nobody
CMD ["python", "smoke.py"]
