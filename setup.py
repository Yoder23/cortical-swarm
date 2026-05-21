from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="cortical-swarm",
    version="1.0.0",
    description="Infinite-context AI processing via overlapping BrainStem windows with SHA256-validated handoffs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Yoder23",
    url="https://github.com/Yoder23/cortical-swarm",
    packages=find_packages(exclude=["tests*", "benchmarks*", "examples*"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0",
        "numpy>=1.21",
    ],
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="ai infinite-context brain-stem swarm architecture transformer handoff",
)
