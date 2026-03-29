FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8050

ENV FR24_API_TOKEN=""

CMD ["python", "app.py"]
