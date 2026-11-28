FROM python:3.13-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
RUN useradd -m support && install -d -o support -g support /home/support/.cache
COPY --chown=support:support . .
USER support
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


