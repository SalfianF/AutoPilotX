from setuptools import setup, find_packages

setup(
    name="autopilotx",
    version="0.1.0",
    description="Autonomous AI Inference Engine with Self-Optimizing GPU Workloads",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="AutoPilotX Team",
    url="https://github.com/SalfianF/AutoPilotX",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "click>=8.1.0",
        "pyyaml>=6.0",
        "aiohttp>=3.9.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0",
            "ruff>=0.1.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "autopilotx=autopilotx.cli.main:cli",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
