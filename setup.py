"""
Setup configuration for Milligrad package.
"""

import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="milligrad",
    version="0.1.0",
    author="Hasan Yunus Sarıoğlu",
    author_email="hyunussarioglu@gmail.com",
    description="A tiny tensor-based autograd engine with a small PyTorch-like neural network library on top.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/hyunussarioglu/milligrad",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    extras_require={
        "dev": ["pytest", "torch"],  # For testing and comparison
    },
)
