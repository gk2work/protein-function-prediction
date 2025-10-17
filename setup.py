#!/usr/bin/env python3
"""
Setup script for Protein Function Prediction System
"""

from setuptools import setup, find_packages
import os

# Read the README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
def read_requirements(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]

requirements = read_requirements("requirements.txt")

setup(
    name="protein-function-prediction",
    version="1.0.0",
    author="Bioinformatics ML Research Team",
    author_email="research@example.com",
    description="CAFA5-style protein function prediction using deep learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/username/protein-function-prediction",
    packages=find_packages(include=["src", "src.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.7.0",
            "isort>=5.12.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "gpu": ["torch", "torchvision", "torchaudio"],
    },
    entry_points={
        "console_scripts": [
            "protein-predict=src.inference_api:main",
            "protein-train=src.training_pipeline:main",
            "protein-evaluate=src.evaluation_metrics:main",
            "protein-preprocess=src.data_preprocessing:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.json", "*.txt"],
    },
    zip_safe=False,
    keywords="protein function prediction bioinformatics machine learning CAFA GO terms",
    project_urls={
        "Bug Reports": "https://github.com/username/protein-function-prediction/issues",
        "Source": "https://github.com/username/protein-function-prediction",
        "Documentation": "https://protein-function-prediction.readthedocs.io/",
    },
)