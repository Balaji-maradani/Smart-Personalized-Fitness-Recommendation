# Smart Personalized Fitness and Diet Recommendation System

This repository contains the implementation and supporting materials for the research paper:

**"Smart Personalized Fitness and Diet Recommendation System Using LLM-Based Conversational Profiling and Fuzzy Logic"**

## Overview

The proposed framework generates personalized workout and diet recommendations by integrating:

- 🤖 LLM-Based Conversational Profiling
- 📊 K-Means Clustering
- 🧠 Mamdani Fuzzy Inference System
- 🥗 Personalized Workout and Diet Recommendation

The system collects user information through natural language conversations, extracts structured features, groups users into fitness clusters, and generates adaptive recommendations based on physical and behavioral characteristics.

---

## Repository Structure

```
Smart-Personalized-Fitness-Recommendation/
│
├── llm_conversational_profiler.py
├── fuzzy_27_rules_implementation.py
├── generate_ieee_figures.py
└── README.md
```

---

## Files

### llm_conversational_profiler.py

Implements the LLM-based conversational profiling module that converts user responses into structured fitness attributes.

### fuzzy_27_rules_implementation.py

Implements the Mamdani Fuzzy Inference System consisting of 27 fuzzy rules for workout intensity recommendation.

### generate_ieee_figures.py

Generates the figures used in the IEEE research paper, including clustering validation and fuzzy membership function plots.

---

## Methodology

The proposed system follows four major stages:

1. Conversational User Profiling using LLM
2. Feature Extraction and Data Preprocessing
3. User Profiling using K-Means Clustering
4. Mamdani Fuzzy Logic-based Recommendation Generation

---

## Technologies Used

- Python 3.x
- NumPy
- Pandas
- Scikit-learn
- Scikit-fuzzy
- Matplotlib

---

## Research Paper

This repository accompanies the IEEE conference paper:

**Smart Personalized Fitness and Diet Recommendation System Using LLM-Based Conversational Profiling and Fuzzy Logic**

---

## Authors

- Maradani Balaji
- Varunkrishna B
- Dr. J. Nirmalraj

Department of Computer Science and Engineering

Amrita Vishwa Vidyapeetham, Chennai, India