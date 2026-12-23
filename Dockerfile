# Only for computers on which PyTorch cannot be installed, such as a Mac with an Intel chip.
# Everybody else uses a virtual environment. The lesson "Setting up" says how.
FROM python:3.13-slim
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore -r /tmp/requirements.txt
ENV PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib TORCH_HOME=/course/weights
WORKDIR /course
CMD ["bash"]
