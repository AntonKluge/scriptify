# Python 3.11 base
FROM mcr.microsoft.com/devcontainers/python:3.11-bullseye

ARG DEBIAN_FRONTEND=noninteractive

# Install essential build tools and utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    wget \
    ca-certificates \
    gnupg \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# Node.js 22 + npm
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && \
    apt-get install -y --no-install-recommends nodejs

# claude-code & gemini CLI
RUN npm install -g @anthropic-ai/claude-code && \
    npm install -g @google/gemini-cli

# Switch to vscode user for Poetry installation
USER vscode

# Install Poetry for vscode user
RUN curl -sSL https://install.python-poetry.org | python3 - \
 && echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc

# Switch back to root to set up system-wide access
USER root

# Create symlink for system-wide access
RUN ln -s /home/vscode/.local/bin/poetry /usr/local/bin/poetry

# Set environment variables
ENV POETRY_VIRTUALENVS_IN_PROJECT=true \
    PYTHONUNBUFFERED=1 \
    PATH="/home/vscode/.local/bin:$PATH"

# Switch back to vscode user
USER vscode

WORKDIR /workspace

CMD ["bash"]
