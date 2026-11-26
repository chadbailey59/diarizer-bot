FROM python:3.12-slim
WORKDIR /app
COPY server.py /app/server.py
COPY dist /app/dist
EXPOSE 8080
CMD ["python", "-u", "/app/server.py"]
