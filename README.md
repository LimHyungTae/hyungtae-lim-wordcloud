# Hyungtae Lim's Research Word Cloud

A word cloud generator that visualizes research keywords extracted from publication titles.

## Overview

This project extracts keywords from academic paper titles (conferences and journals) and generates beautiful word clouds in multiple styles. The keywords reflect research focus areas including **LiDAR**, **SLAM**, **Point Cloud**, **Segmentation**, **Odometry**, and **Robust** perception systems.

## Usage

```bash
python3 generate_wordcloud.py
```

## Output Styles

### Style 1 - Vibrant
Multi-color scheme with red, blue, orange, teal, green, and purple.

![Style 1 - Vibrant](wordcloud_style1_vibrant.png)

### Style 2 - Warm
Warm color scheme with reds, oranges, and yellows.

![Style 2 - Warm](wordcloud_style2_warm.png)

### Style 3 - Cool
Cool color scheme with blues, teals, greens, and purples.

![Style 3 - Cool](wordcloud_style3_cool.png)

### Style 4 - Professional
Clean professional look with dark grays, blues, and red accents.

![Style 4 - Professional](wordcloud_style4_professional.png)

### Style 5 - Viridis
Viridis colormap with green-blue-yellow tones for excellent visibility.

![Style 5 - Viridis](wordcloud_style5_viridis.png)

## Requirements

```bash
pip install wordcloud matplotlib
```
