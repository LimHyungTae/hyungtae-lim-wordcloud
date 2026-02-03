from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re
from collections import Counter

# Publication titles extracted from LaTeX files
titles = [
    # Conference papers
    "SaWa-ML: Structure-Aware Pose Correction and Weight Adaptation-Based Robust Multi-Robot Localization",
    "VGGT-SLAM: Dense RGB SLAM Optimized on the SL(4) Manifold",
    "BUFFER-X: Towards Zero-Shot Point Cloud Registration in Diverse Scenes",
    "KISS-Matcher: Fast and Robust Point Cloud Registration Revisited",
    "MambaGlue: Fast and Robust Local Feature Matching With Mamba",
    "HeLiMOS: A Dataset for Moving Object Segmentation in 3D Point Clouds From Heterogeneous LiDAR Sensors",
    "Contextrast: Contextual Contrastive Learning for Semantic Segmentation",
    "B-TMS: Bayesian Traversable Terrain Modeling and Segmentation Across 3D LiDAR Scans and Maps for Enhanced Off-Road Navigation",
    "Object-Aware Domain Generalization for Object Detection",
    "TOSS: Real-time Tracking and Moving Object Segmentation for Static Scene Mapping",
    "Enhancing Robustness of Line Tracking Through Semi-Dense Epipolar Search in Line-based SLAM",
    "ERASOR2: Instance-Aware Robust 3D Mapping of the Static World in Dynamic Scenes",
    "AdaLIO: Robust Adaptive LiDAR-Inertial Odometry in Degenerate Indoor Environments",
    "ORORA: Outlier-Robust Radar Odometry",
    "Volumetric Vegetation Monitoring From LiDAR Scans With Ground Estimation",
    "Patchwork++: Fast and Robust Ground Segmentation Solving Partial Under-Segmentation Using 3D point cloud",
    "eCDT: Event Clustering for Simultaneous Feature Detection and Tracking",
    "PaGO-LOAM: Robust ground-optimized LiDAR odometry",
    "A Single Correspondence Is Enough: Robust Global Registration to Avoid Degeneracy in Urban Environments",
    "Equivariance-Bridged SO(2)-Invariant Representation Learning Using Graph Convolutional Network",
    "Low-level Pose Control of Tilting Multirotor for Wall Perching Tasks Using Reinforcement Learning",
    "REAL: Rapid Exploration With Active Loop-Closing Toward Large-Scale 3D Mapping Using UAVs",
    "MSDPN: Monocular Depth Prediction With Partial Laser Observation Using Multi-stage Neural Networks",
    "Normal Distributions Transform is Enough: Real-Time 3D Scan Matching for Pose Correction of Mobile Robot Under Large Odometry Uncertainties",
    "RONet: Real-Time Range-Only Indoor Localization via Stacked Bidirectional LSTM with Residual Attention",
    "Light-Weight Deep Neural Networks for Multi-Target Classification",
    "UWB-Based Indoor Localization Using Ray-Tracing Algorithm",
    "Effective Indoor Robot Localization by Stacked Bidirectional LSTM Using Beacon-Based Range Measurements",
    "Recurrent Neural Networks for Range-Based Indoor Robot Localization",
    # Journal papers
    "Contextrast++: Robust Multi-Scale Contextual Contrastive Learning for Semantic Segmentation",
    "Multi-Mapcher: Loop Closure Detection-Free Heterogeneous LiDAR Multi-Session SLAM Leveraging Outlier-Robust Registration for Autonomous Vehicles",
    "Obstacle-Aware Quadrupedal Locomotion With Resilient Multi-Modal Reinforcement Learning",
    "LVI-Q: Robust LiDAR-Visual-Inertial-Kinematic Odometry for Quadruped Robots Using Tightly-Coupled and Efficient Alternating Optimization",
    "GenZ-ICP: Generalizable and Degeneracy-Robust LiDAR Odometry Using an Adaptive Weighting",
    "DynaVINS++: Robust Visual-Inertial State Estimator in Dynamic Environments by Adaptive Truncated Least Squares and Stable State Recovery",
    "CLOi-Mapper: Consistent, Lightweight, Robust, and Incremental Mapper With Embedded Systems for Commercial Robot Services",
    "Similar but Different: A Survey of Ground Segmentation and Traversability Estimation for Terrestrial Robots",
    "Quatro++: Robust Global Registration Exploiting Ground Segmentation for Loop Closing in LiDAR SLAM",
    "LiDAR-Camera Loop Constraints For Cross-Modal Place Recognition",
    "X-MAS: Extremely Large-Scale Multi-Modal Sensor Dataset for Outdoor Surveillance in Real Environments",
    "DynaVINS: A Visual-Inertial SLAM for Dynamic Environments",
    "TRAVEL: Traversable Ground and Above-Ground Object Segmentation Using Graph Representation of 3D LiDAR Scans",
    "G2P-SLAM: Generalized RGB-D SLAM Framework for Mobile Robots in Low-Dynamic Environments",
    "What If There Was No Revisit? Large-Scale Graph-based SLAM with Traffic Sign Detection in an HD Map Using LiDAR Inertial Odometry",
    "Deep Learning-Aided Synthetic Airspeed Estimation of UAVs for Analytical Redundancy with a Temporal Convolutional Network",
    "Patchwork: Concentric Zone-Based Region-Wise Ground Segmentation With Ground Likelihood Estimation Using a 3D LiDAR Sensor",
    "State Estimation of HALE UAV With Deep Learning-Aided Virtual AOA/SSA Sensor for Analytical Redundancy",
    "ERASOR: Egocentric Ratio of Pseudo Occupancy-Based Dynamic Object Removal for Static 3D Point Cloud Map Building",
]

# Stopwords to exclude
stopwords = {
    'a', 'an', 'the', 'of', 'for', 'in', 'on', 'to', 'with', 'and', 'or', 'is',
    'by', 'from', 'as', 'using', 'via', 'based', 'toward', 'towards', 'under',
    'but', 'if', 'no', 'was', 'there', 'what', 'its', 'into', 'across', 'through',
    'that', 'this', 'be', 'are', 'at', 'it', 'not', 'was', 'were', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
    'may', 'might', 'must', 'can', 'shall', '3d', '4', 'sl', '2', 'enough', 'different',
    'similar', 'extremely', 'large', 'scale', 'multi', 'single', 'partial', 'real',
    'time', 'fast', 'low', 'high', 'level', 'stage', 'only', 'free', 'aided',
    # Paper acronyms (single noun before colon)
    'mambaglue', 'helimos', 'buffer-x', 'kiss-matcher', 'patchwork', 'patchwork++',
    'vggt-slam', 'contextrast', 'contextrast++', 'b-tms', 'toss', 'erasor2', 'erasor',
    'adalio', 'orora', 'ecdt', 'pago-loam', 'real', 'msdpn', 'ronet', 'multi-mapcher',
    'lvi-q', 'genz-icp', 'dynavins', 'dynavins++', 'cloi-mapper', 'quatro++',
    'x-mas', 'travel', 'g2p-slam', 'sawa-ml', 'mamba',
    # Additional rejected words
    'revisited', 'local', 'global', 'stacked',
    # Analytical and Redundancy handled separately
    'analytical', 'redundancy',
}

# Count occurrences of "Analytical Redundancy" phrase
analytical_redundancy_count = sum(1 for t in titles if 'analytical redundancy' in t.lower())

# Extract words from titles
all_words = []
for title in titles:
    # Remove special characters but keep hyphens within words
    title = re.sub(r'[():,\'\"\+\$\^]', ' ', title)
    words = title.split()
    for word in words:
        # Clean up word
        word = word.strip('-').strip()
        if len(word) > 2 and word.lower() not in stopwords:
            # Keep acronyms uppercase, others as-is for better visual
            if word.isupper() and len(word) <= 10:
                all_words.append(word)
            else:
                all_words.append(word.title())

# Count word frequencies
word_counts = Counter(all_words)

# Merge similar terms and boost important keywords
merged_keywords = {}
for word, count in word_counts.items():
    # Normalize some terms
    normalized = word
    if word.lower() in ['lidar', 'lidars']:
        normalized = 'LiDAR'
    elif word.lower() in ['slam']:
        normalized = 'SLAM'
    elif word.lower() in ['robot', 'robots', 'robotic', 'robotics']:
        normalized = 'Robot'
    elif word.lower() in ['segmentation']:
        normalized = 'Segmentation'
    elif word.lower() in ['odometry']:
        normalized = 'Odometry'
    elif word.lower() in ['registration']:
        normalized = 'Registration'
    elif word.lower() in ['localization']:
        normalized = 'Localization'
    elif word.lower() in ['point', 'cloud', 'clouds']:
        normalized = 'Point Cloud'
    elif word.lower() in ['ground']:
        normalized = 'Ground'
    elif word.lower() in ['robust', 'robustness']:
        normalized = 'Robust'
    elif word.lower() in ['dynamic', 'dynamics']:
        normalized = 'Dynamic'
    elif word.lower() in ['learning']:
        normalized = 'Learning'
    elif word.lower() in ['deep']:
        normalized = 'Deep Learning'
    elif word.lower() in ['neural', 'networks', 'network']:
        normalized = 'Neural Network'
    elif word.lower() in ['inertial']:
        normalized = 'Inertial'
    elif word.lower() in ['visual']:
        normalized = 'Visual'
    elif word.lower() in ['mapping', 'map', 'maps', 'mapper']:
        normalized = 'Mapping'
    elif word.lower() in ['detection']:
        normalized = 'Detection'
    elif word.lower() in ['tracking']:
        normalized = 'Tracking'
    elif word.lower() in ['estimation', 'estimator']:
        normalized = 'Estimation'
    elif word.lower() in ['object', 'objects']:
        normalized = 'Object'
    elif word.lower() in ['scene', 'scenes']:
        normalized = 'Scene'
    elif word.lower() in ['indoor']:
        normalized = 'Indoor'
    elif word.lower() in ['environment', 'environments']:
        normalized = 'Environment'
    elif word.lower() in ['sensor', 'sensors']:
        normalized = 'Sensor'
    elif word.lower() in ['uav', 'uavs']:
        normalized = 'UAV'
    elif word.lower() in ['mobile']:
        normalized = 'Mobile'
    elif word.lower() in ['loop']:
        normalized = 'Loop Closing'
    elif word.lower() in ['global']:
        normalized = 'Global'
    elif word.lower() in ['semantic']:
        normalized = 'Semantic'
    elif word.lower() in ['traversable', 'traversability']:
        normalized = 'Traversability'
    elif word.lower() in ['feature']:
        normalized = 'Feature'
    elif word.lower() in ['matching']:
        normalized = 'Matching'
    elif word.lower() in ['pose']:
        normalized = 'Pose'
    elif word.lower() in ['camera']:
        normalized = 'Camera'
    elif word.lower() in ['radar']:
        normalized = 'Radar'
    elif word.lower() in ['range']:
        normalized = 'Range'
    elif word.lower() in ['graph']:
        normalized = 'Graph'
    elif word.lower() in ['reinforcement']:
        normalized = 'Reinforcement Learning'
    elif word.lower() in ['contrastive']:
        normalized = 'Contrastive Learning'
    elif word.lower() in ['adaptive']:
        normalized = 'Adaptive'
    elif word.lower() in ['autonomous']:
        normalized = 'Autonomous'
    elif word.lower() in ['vehicles', 'vehicle']:
        normalized = 'Vehicle'
    elif word.lower() in ['terrain']:
        normalized = 'Terrain'
    elif word.lower() in ['moving']:
        normalized = 'Moving Object'
    elif word.lower() in ['static']:
        normalized = 'Static'
    elif word.lower() in ['outlier', 'outliers']:
        normalized = 'Outlier'
    elif word.lower() in ['dataset']:
        normalized = 'Dataset'
    elif word.lower() in ['prediction']:
        normalized = 'Prediction'
    elif word.lower() in ['quadruped', 'quadrupedal']:
        normalized = 'Quadruped'
    elif word.lower() in ['heterogeneous']:
        normalized = 'Heterogeneous'
    elif word.lower() in ['lstm']:
        normalized = 'LSTM'
    elif word.lower() in ['rgb', 'rgb-d']:
        normalized = 'RGB'
    elif word.lower() in ['scan', 'scans']:
        normalized = 'Scan'
    else:
        normalized = word

    merged_keywords[normalized] = merged_keywords.get(normalized, 0) + count

# Add "Analytical Redundancy" as a combined term
if analytical_redundancy_count > 0:
    merged_keywords['Analytical Redundancy'] = analytical_redundancy_count

# Filter out low-frequency words and adjust weights
final_keywords = {k: v for k, v in merged_keywords.items() if v >= 1}

# Boost "Robust" to ensure it's the largest and in the center
if 'Robust' in final_keywords:
    final_keywords['Robust'] = final_keywords['Robust']  # Triple the weight

print("Keywords for word cloud:")
for k, v in sorted(final_keywords.items(), key=lambda x: -x[1])[:30]:
    print(f"  {k}: {v}")

# Custom color functions for different styles
import random

def color_func_vibrant(word, font_size, position, orientation, random_state=None, **kwargs):
    """Vibrant multi-color scheme like the reference"""
    colors = [
        '#E74C3C',  # Red
        '#3498DB',  # Blue
        '#E67E22',  # Orange
        '#1ABC9C',  # Teal
        '#2ECC71',  # Green
        '#9B59B6',  # Purple
        '#F39C12',  # Yellow-orange
        '#34495E',  # Dark gray
        '#16A085',  # Dark teal
        '#C0392B',  # Dark red
    ]
    return random.choice(colors)

def color_func_warm(word, font_size, position, orientation, random_state=None, **kwargs):
    """Warm color scheme - reds, oranges, yellows"""
    colors = [
        '#E74C3C',  # Red
        '#E67E22',  # Orange
        '#F39C12',  # Yellow-orange
        '#D35400',  # Pumpkin
        '#C0392B',  # Dark red
        '#F1C40F',  # Yellow
        '#E91E63',  # Pink
        '#FF5722',  # Deep orange
    ]
    return random.choice(colors)

def color_func_cool(word, font_size, position, orientation, random_state=None, **kwargs):
    """Cool color scheme - blues, teals, greens"""
    colors = [
        '#3498DB',  # Blue
        '#1ABC9C',  # Teal
        '#2ECC71',  # Green
        '#9B59B6',  # Purple
        '#16A085',  # Dark teal
        '#2980B9',  # Dark blue
        '#27AE60',  # Dark green
        '#8E44AD',  # Dark purple
    ]
    return random.choice(colors)

def color_func_professional(word, font_size, position, orientation, random_state=None, **kwargs):
    """Professional color scheme with accent"""
    colors = [
        '#2C3E50',  # Dark blue-gray
        '#34495E',  # Gray
        '#1ABC9C',  # Teal
        '#3498DB',  # Blue
        '#E74C3C',  # Red (accent)
        '#7F8C8D',  # Gray
        '#2980B9',  # Dark blue
    ]
    return random.choice(colors)

# Style configurations
styles = [
    {
        'name': 'style1_vibrant',
        'color_func': color_func_vibrant,
        'prefer_horizontal': 0.9,  # Horizontal for Robust
        'max_font_size': 150,
        'colormap': None,
    },
    {
        'name': 'style2_warm',
        'color_func': color_func_warm,
        'prefer_horizontal': 0.7,
        'max_font_size': 140,
        'colormap': None,
    },
    {
        'name': 'style3_cool',
        'color_func': color_func_cool,
        'prefer_horizontal': 0.65,
        'max_font_size': 160,
        'colormap': None,
    },
    {
        'name': 'style4_professional',
        'color_func': color_func_professional,
        'prefer_horizontal': 0.9,  # Horizontal for Robust
        'max_font_size': 180,
        'colormap': None,
        'random_state': 7,  # Different seed for better centering
    },
    {
        'name': 'style5_viridis',
        'color_func': None,
        'prefer_horizontal': 0.9,  # More horizontal for better visibility
        'max_font_size': 180,
        'colormap': 'viridis',
    },
]

# Generate all styles
for style in styles:
    wc_params = {
        'width': 1400,
        'height': 600,
        'background_color': 'white',
        'max_words': 80,
        'prefer_horizontal': style['prefer_horizontal'],
        'min_font_size': 12,
        'max_font_size': style['max_font_size'],
        'relative_scaling': 0.5,
        'random_state': style.get('random_state', 42),
    }

    # Add colormap if specified
    if style['colormap']:
        wc_params['colormap'] = style['colormap']

    wordcloud = WordCloud(**wc_params).generate_from_frequencies(final_keywords)

    # Apply custom color function if specified
    if style['color_func']:
        wordcloud.recolor(color_func=style['color_func'])

    plt.figure(figsize=(16, 7))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout(pad=0)
    filename = f"wordcloud_{style['name']}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved: {filename}")
    plt.close()

print("\nAll styles generated!")
