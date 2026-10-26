# Image pour Hugging Face Spaces (SDK Docker) ou tout hébergeur Docker gratuit.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir --user -r app/requirements.txt
ENV PATH="/home/user/.local/bin:$PATH"
COPY --chown=user diabete/ diabete/
COPY --chown=user app/ app/
COPY --chown=user models/ models/
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
