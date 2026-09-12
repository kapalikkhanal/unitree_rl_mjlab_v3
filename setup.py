"""Installation script for the 'unitree_rl_mjlab' python package."""

from setuptools import setup, find_packages

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    "mjlab==1.2.0",
    "mujoco-warp==3.6.0",
    "mujoco==3.6.0",
    "rsl-rl-lib==5.0.1",
    "tyro==1.0.12",
]

# Installation operation
setup(
    name="unitree_rl_mjlab",
    packages=find_packages(include=["src", "src.*"]),
    version="0.0.1",
    install_requires=INSTALL_REQUIRES,
)
