from setuptools import setup, find_packages

# Read the README file for the long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements from requirements.txt
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.split("#", 1)[0].strip() for line in fh if line.split("#", 1)[0].strip()]

setup(
    name="ssl-rl",
    version="0.1.0",
    author="SSL-RL Team",
    author_email="",
    description="A unified framework for self-supervised learning algorithms in reinforcement learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    dependency_links=[
        "git+https://github.com/astooke/rlpyt.git@master#egg=rlpyt"
    ],
    extras_require={
        "dev": [
            "pytest>=6.0.0",
            "pytest-cov>=2.12.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
        "wandb": ["wandb>=0.12.0"],
        "hydra": ["hydra-core>=1.1.0"],
        "neptune": ["neptune-client>=0.16.0"],
    },
    entry_points={
        "console_scripts": [
            "ssl-rl-train=sslrl.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["configs/*.yaml"],
    },
    keywords="reinforcement learning, self-supervised learning, computer vision, AI",
)
