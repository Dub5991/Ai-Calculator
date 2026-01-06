"""
Project setup and installation configuration.
"""

from setuptools import setup, find_packages

setup(
    name="ai-calculation-engine",
    version="1.0.0",
    description="Professional AI/ML calculation and tensor manipulation tool",
    author="AI Engine Team",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=22.0",
            "pylint>=2.0",
            "mypy>=0.9",
        ],
    },
    entry_points={
        "console_scripts": [
            "ai-engine=src.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
