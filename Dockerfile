FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /video_app

COPY req.txt /app/
RUN pip install --upgrade pip && \
    pip install -r req.txt
RUN pip install torch==2.2.0+cpu torchvision==0.17.0+cpu torchaudio==2.2.0+cpu -f

COPY nginx/nginx.conf /etc/nginx/conf.d/

COPY . /video_app/


CMD ["uvicorn", "main:video_app","--host 0.0.0.0", "-port 8000"]