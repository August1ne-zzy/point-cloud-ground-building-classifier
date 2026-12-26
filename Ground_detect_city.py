"""Compatibility entry point for the city classification rules.

Original annotations from Ground_detect_city.py at 90a3f01.
They document the coursework. This adapter was added with AI assistance.

#ground detect ver 1  2025  team.orange
#tool.1 地面中心四近傍 ver.2 GAN 25.11.19
#use xy to get index ver.3 GAN 25.11.19
#拡散関数 ver2 ZHU 25.11.12
"""

from pointcloud.cli import main

if __name__ == "__main__":
    raise SystemExit(main(command="classify", mode="city"))
