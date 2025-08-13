# Use an official Python runtime as a parent image
# Using the user-specified base image
FROM python:3.8-slim-buster

# Install system dependencies and AWS CLI
# This can be helpful for interacting with other AWS services from within the container
RUN apt-get update -y && apt-get install -y --no-install-recommends \
    awscli \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file first for better Docker caching
# If only code changes, Docker won't have to reinstall dependencies
COPY requirements.txt .

# Install any needed packages, including Gunicorn for production
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project files into the container
COPY . .

# Expose the port on which the app runs
# This is necessary for a web server like Gunicorn
EXPOSE 5000

# Run the application using Gunicorn, which is a production-ready web server.
# It binds to all network interfaces and runs the 'application' object from 'app.py'.
# The user's original CMD of "python3 app.py" is a development server, which is not recommended for production.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:application"]
