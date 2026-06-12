#!/usr/bin/env python3
"""
setup.py — minimal setup for editable installs.
Prefer pyproject.toml for new projects; this is kept for compatibility.
"""
from setuptools import find_packages, setup

setup(
    name="qc-rag",
    version="1.0.0",
    description="QC-RAG: AI-assisted Facebook comment annotation with online learning",
    author="lisan0007",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        "requests",
    ],
    entry_points={
        "console_scripts": [
            "qc-rag-web=qc_rag.web_app:main",
            "qc-rag-cli=qc_rag.cli:main",
        ]
    },
)
