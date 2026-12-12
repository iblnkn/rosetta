#!/usr/bin/env python
# Copyright 2025 Isaac Blankenau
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
Setup for lerobot_rosetta - Rosetta's LeRobot policy model, run by inference_node.

Deliberately NOT named with a 'lerobot_robot_*'/'lerobot_teleoperator_*'
prefix: those names are reserved for LeRobot's plugin auto-discovery. The
LeRobot-discovered Robot plugin lives in lerobot_robot_rosetta; this package
is the other direction - it plugs LeRobot into rosetta via entry points.
"""

import os

from setuptools import find_packages, setup

package_name = "lerobot_rosetta"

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
        "numpy",
        "pyyaml",
        "lerobot>=0.7,<0.8",
        "rosetta",  # the PolicyModel protocol and the inference request and reply types
        "torch",  # the model
    ],
    entry_points={
        # Resolved by name by the framework-agnostic inference_node, so
        # rosetta core never imports lerobot. The robot side runs core's
        # chunk runner and needs nothing from this package.
        "rosetta.policy_models": [
            "lerobot = lerobot_rosetta.model:LeRobotPolicyModel",
        ],
    },
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    author="Isaac Blankenau",
    author_email="isaac.blankenau@gmail.com",
    maintainer="Isaac Blankenau",
    maintainer_email="isaac.blankenau@gmail.com",
    keywords=["ros2", "lerobot", "robotics", "rosetta"],
    classifiers=[
        "Intended Audience :: Developers",
        "Programming Language :: Python",
        "Topic :: Software Development",
        "Topic :: Scientific/Engineering",
    ],
    description="Rosetta's LeRobot policy model, run by inference_node.",
    license="Apache-2.0",
)
