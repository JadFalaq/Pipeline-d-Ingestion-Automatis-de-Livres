FROM apache/airflow:2.7.3

USER root

# Install system dependencies
RUN apt-get update \
  && apt-get install -y --no-install-recommends \
         vim \
         libmagic1 \
  && rm -rf /var/lib/apt/lists/*

USER airflow

# Install Python requirements
COPY requirements-airflow.txt /requirements-airflow.txt
RUN pip install --no-cache-dir -r /requirements-airflow.txt

# Copy utility modules
COPY utils /opt/airflow/dags/utils
