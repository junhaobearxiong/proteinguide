#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Helper script to run training with a YAML config file.
"""

import argparse
import yaml
import sys
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train CATH classifier with config file"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to config YAML file"
    )
    return parser.parse_args()


def main():
    # Parse arguments
    args = parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Convert config to command line arguments
    cmd_args = []
    for key, value in config.items():
        if isinstance(value, bool):
            if value:
                cmd_args.append(f"--{key}")
        else:
            cmd_args.append(f"--{key}")
            cmd_args.append(str(value))

    # Create the command
    cmd = [sys.executable, "models/train_fold_classifier.py"] + cmd_args

    # Print command
    print("Running command:")
    print(" ".join(cmd))

    # Run the command
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
