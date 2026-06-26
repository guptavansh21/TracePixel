# 1. Base image (Python 3.10)
FROM python:3.10-slim

# 2. Hugging Face security requirement: Create a non-root user
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

# 3. Set the working directory
WORKDIR /home/user/app

# 4. Copy requirements and install them
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# 5. Copy the rest of the project files (main.py, frontend folder, etc.)
COPY --chown=user . .

# 6. Make sure temp_videos folder exists for our uploads
RUN mkdir -p temp_videos

# 7. Hugging Face Spaces runs on port 7860
EXPOSE 7860

# 8. The command to start our backend server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]