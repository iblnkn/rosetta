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
Setup for starvla_rosetta - Rosetta's starVLA policy model, run by inference_node.

The model is a client of starVLA's own websocket policy server, so this
package imports neither starVLA nor torch.
"""

import os
from glob import glob

from setuptools import find_packages, setup

package_name = "starvla_rosetta"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        (os.path.join("share", package_name), ["package.xml"]),
        (os.path.join("share", package_name, "params"), glob("params/*.yaml")),
    ],
    install_requires=[
        "setuptools",
        "numpy",
        "msgpack",
        "websockets>=15",
        "rosetta",  # the PolicyModel protocol and the inference request and reply types
    ],
    entry_points={
        # Resolved by name by the framework-agnostic inference_node.
        "rosetta.policy_models": [
            "starvla = starvla_rosetta.model:StarVLAPolicyModel",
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
    description="Experimental: Rosetta's starVLA policy model, run by inference_node.",
    license="Apache-2.0",
)
