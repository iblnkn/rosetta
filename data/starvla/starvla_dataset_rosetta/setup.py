#!/usr/bin/env python
# Copyright 2026 Isaac Blankenau
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Setup for starvla_dataset_rosetta - Rosetta's starVLA data hooks.

rosetta-starvla-modality runs in Rosetta's environment. rosetta-starvla-train
runs in starVLA's own: install this package there with ``pip install
--no-deps``, since starVLA's environment can't hold Rosetta, and the
training hook imports only starVLA and the standard library.
"""

import os

from setuptools import find_packages, setup

package_name = "starvla_dataset_rosetta"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        (os.path.join("share", package_name), ["package.xml"]),
    ],
    install_requires=[
        "setuptools",
        "rosetta",  # rosetta-starvla-modality reads the contract
        "lerobot_dataset_rosetta",  # where a Rosetta port keeps its contract
    ],
    entry_points={
        "console_scripts": [
            "rosetta-starvla-modality = starvla_dataset_rosetta.modality:main",
            "rosetta-starvla-train = starvla_dataset_rosetta.train:main",
            "rosetta-starvla-serve = starvla_dataset_rosetta.serve:main",
        ],
    },
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    author="Isaac Blankenau",
    author_email="isaac.blankenau@gmail.com",
    maintainer="Isaac Blankenau",
    maintainer_email="isaac.blankenau@gmail.com",
    keywords=["ros2", "starvla", "robotics", "rosetta"],
    classifiers=[
        "Intended Audience :: Developers",
        "Programming Language :: Python",
        "Topic :: Software Development",
        "Topic :: Scientific/Engineering",
    ],
    description=(
        "Experimental: Rosetta's starVLA hooks: modality.json for a Rosetta port, starVLA's trainer on it, "
        "and starVLA's server for the checkpoint."
    ),
    license="Apache-2.0",
)
