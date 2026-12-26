"""Compatibility entry point for the plain classification rules.

Original annotations from Ground_detect_plain.py at 90a3f01.
They document the coursework. This adapter was added with AI assistance.

#ground detect ver 1  2025  team.orange
#step.0 ファイルイン　ver.1 ZHU 25.10.19
#tool.0.0 四近傍点idx ver.3 ZHU 25.10.23
#tool.0.0.1　ある近傍点の反対側の近傍点のidx確定 ver.2 GAN 25.10.23
#tool.0.1 符号付角度計算 ver.3 ZHU 25.11.19
#tool.0.2 符号付相対高度 ver.1 ZHU 25.10.19
#step.2 基準値に最も近い未判定点idx確定 ver.3:GAN 25.10.23
#tool.1 地面中心四近傍 ver.2 GAN 25.11.19
#tool.2 川中心四近傍 ver.2 ZHU 25.11.19
#tool.3 建物中心四近傍 ver.2 ZHU 25.11.19
#tool.4 木中心四近傍 ver.1 GAN 25.10.19
#use xy to get index ver.3 ZHU 25.11.19
#step.1 基準値確定　ver.3:GAN 25.11.17
#拡散関数 ver2 2025.11.19
"""

from pointcloud.cli import main

if __name__ == "__main__":
    raise SystemExit(main(command="classify", mode="plain"))
