FROM pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime AS runtime

# Install basic utilities and OpenGL runtime deps for napari/vispy
RUN apt-get update \
    && apt-get install -y git sudo curl wget iproute2 libgl1-mesa-glx libgles2-mesa libegl1-mesa libx11-6 libxext6 libxrender1 libsm6 libxrandr2 libxi6 libxkbcommon-x11-0 libxcb1 build-essential \
    && rm -rf /var/lib/apt/lists/*

# Add user so we don't need to run VS Code as root
ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# Create the user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME -s /usr/bin/bash \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# [Optional] Set the default user. Omit if you want to keep the default as root.
USER $USERNAME

# Copy requirements.txt and install dependencies
COPY requirements.txt .

# Headless environment used for the DMD TEM paper.
FROM runtime AS tem
COPY tem-constraints.txt .
USER root
ENV PYTHONUSERBASE=/opt/tem-python
ENV PATH=/opt/tem-python/bin:${PATH}
RUN python -m pip install --user --no-cache-dir -r requirements.txt -c tem-constraints.txt \
    && python -m pip install --user --no-cache-dir --no-deps empanada-dl==0.1.7
USER $USERNAME

FROM runtime AS development
RUN pip install --upgrade --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps empanada-dl

# Install napari in conda environment from empanada_env.yaml
COPY empanada_env.yml .
RUN conda env create -f empanada_env.yml
