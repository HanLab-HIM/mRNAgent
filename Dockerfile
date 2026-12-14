FROM python:3.12-slim
WORKDIR /app
COPY requirements-inference.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.7,<3" \
    && pip install --no-cache-dir -r requirements-inference.txt
COPY mRNA_LM/__init__.py mRNA_LM/infer.py ./mRNA_LM/
COPY mRNA_LM/modeling_transformer/*.py ./mRNA_LM/modeling_transformer/
ENTRYPOINT ["python", "-m", "mRNA_LM.infer"]
CMD ["--help"]
