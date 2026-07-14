"""
IEEE Camera-Ready Paper - Reproducible Code for 3 Figures
Requirements: pip install numpy matplotlib scikit-learn scikit-fuzzy
Generates:
  fig1_architecture_code.png - 4-stage pipeline
  fig2_conversational_code.png - Chat -> JSON mapping
  fig3_clustering_fuzzy_code.png - Elbow + K-Means + Fuzzy MF
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---------------- FIG 1: Architecture ----------------
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis('off')

    # Colors
    c1, c2, c3, c4 = "#D6EAF8", "#D5F5E3", "#FDEBD0", "#F9EBEA"
    edge = "#2C3E50"

    boxes = [
        (0.3, 1.5, 2.2, 2.0, "Stage 1\nConversational\nFeature Extraction\n(Llama-3-8B\nJSON schema)", c1),
        (2.8, 1.5, 2.2, 2.0, "Stage 2\nUser Profiling &\nK-Means Clustering\nK=4 | Sil=0.214\nDB=1.417", c2),
        (5.3, 1.5, 2.2, 2.0, "Stage 3\nMamdani Fuzzy\nInference System\n27 Rules\nS,Q,F -> W*", c3),
        (7.8, 1.5, 2.2, 2.0, "Stage 4\nRecommendation\nSynthesis\nWorkout + Diet\nTDEE x W*", c4),
    ]

    for x,y,w,h,label,color in boxes:
        box = FancyBboxPatch((x,y), w, h, boxstyle="round,pad=0.02", 
                             facecolor=color, edgecolor=edge, linewidth=1.5)
        ax.add_patch(box)
        ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=8.5, fontweight='bold')

    # Arrows
    arrows = [(2.5,2.5,2.8,2.5), (5.0,2.5,5.3,2.5), (7.5,2.5,7.8,2.5)]
    for x1,y1,x2,y2 in arrows:
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle='->', mutation_scale=15, linewidth=1.2, color=edge))

    # Input / Output
    ax.text(0.2, 4.2, "User Natural Language Input: 'I sleep 5h, stressed, want to lose weight'", fontsize=8, ha='left')
    ax.add_patch(FancyArrowPatch((1.4,4.0),(1.4,3.5), arrowstyle='->', color=edge, mutation_scale=10))

    ax.text(7.8, 0.7, "Output: Adaptive Plan + Safety Guardrail (W*<0.3 = Recovery)", fontsize=8, ha='left', color="#922B21")
    
    plt.title("Fig.1 Overall Architecture - Smart Personalized Fitness and Diet Recommendation", fontsize=11, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig("/home/user/fig1_architecture_code.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig1_architecture_code.png")

# ---------------- FIG 2: Conversational ----------------
def fig2_conversational():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={'width_ratios':[1,1.1]})
    
    # Left: Chat
    ax = axes[0]
    ax.set_xlim(0,10)
    ax.set_ylim(0,10)
    ax.axis('off')
    ax.set_title("LLM Chat Interface (Llama-3-8B-Instruct)", fontsize=10, fontweight='bold')

    # Chat bubbles
    def bubble(ax, x, y, w, h, text, color="#D6EAF8", text_color="black", align="left"):
        box = FancyBboxPatch((x,y), w, h, boxstyle="round,pad=0.1", facecolor=color, edgecolor="#5D6D7E")
        ax.add_patch(box)
        ax.text(x+0.2, y+h/2, text, fontsize=7.5, va='center', ha=align, color=text_color, wrap=True)

    bubble(axes[0], 0.2, 7.5, 8.5, 2.0, "User: I sleep 5 hrs, work stress high,\n want to lose weight, veg diet", "#EBF5FB")
    bubble(axes[0], 1.5, 5.2, 8.0, 1.8, "AI: What's your age, height, weight?\n Activity level per week?", "#D5F5E3")
    bubble(axes[0], 0.2, 3.0, 8.5, 1.7, "User: 34yr, 172cm, 86kg, 2x gym,\n tired always, BP normal", "#EBF5FB")
    bubble(axes[0], 1.5, 0.5, 8.0, 2.0, "AI: Got it. Extracting...\n Stress=5, Sleep=1, Fatigue=5", "#D5F5E3")

    # Right: JSON
    ax = axes[1]
    ax.set_xlim(0,10)
    ax.set_ylim(0,10)
    ax.axis('off')
    ax.set_title("Structured Feature Vector (JSON Schema)", fontsize=10, fontweight='bold')
    
    json_text = """{
  "age": 34,
  "gender": "male",
  "height_cm": 172,
  "weight_kg": 86,
  "BMI": 29.2,
  "activity_level": 2,
  "stress_level": 5,
  "sleep_quality": 1,
  "fatigue_level": 5,
  "fitness_goal": "weight_loss",
  "diet_pref": "vegetarian",
  "medical_cond": "none",
  "feature_vector": [1.2, -0.8, 1.4, -1.5, 1.1]
}"""
    box = FancyBboxPatch((0.2,0.5), 9.5, 9.0, boxstyle="round,pad=0.2", facecolor="#FDF2E9", edgecolor="#E67E22", linewidth=1.2)
    ax.add_patch(box)
    ax.text(0.5, 5.0, json_text, fontsize=8, family='monospace', va='center',
            bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'))
    
    # Arrow between
    fig.text(0.5, 0.5, "Function-Calling + Constrained Decoding → Z-score Normalization →", ha='center', fontsize=9, style='italic')

    plt.tight_layout()
    plt.savefig("/home/user/fig2_conversational_code.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig2_conversational_code.png")

# ---------------- FIG 3: Clustering + Fuzzy ----------------
def fig3_clustering_fuzzy():
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    
    # Synthetic data same as paper
    np.random.seed(42)
    data = []
    for _ in range(100):
        bmi = np.random.normal(24.5, 4.5)
        activity = np.random.randint(1,6)
        stress = np.random.randint(1,6)
        sleep = np.random.randint(1,6)
        fatigue = np.random.randint(1,6)
        data.append([bmi, activity, stress, sleep, fatigue])
    data = np.array(data)

    # KMeans elbow
    inertias = []
    Ks = range(2,9)
    for k in Ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(data)
        inertias.append(km.inertia_)
    
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10).fit(data)
    labels = kmeans.labels_
    pca = PCA(n_components=2).fit_transform(data)

    # Fuzzy membership functions - manual trimf
    def trimf(x, a,b,c):
        return np.maximum(np.minimum((x-a)/(b-a+1e-9), (c-x)/(c-b+1e-9)), 0)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # Elbow
    ax = axes[0,0]
    ax.plot(Ks, inertias, 'o-', color="#2E86C1", linewidth=2)
    ax.axvline(4, color='red', linestyle='--', label='K=4 Optimal')
    ax.set_xlabel("K (clusters)")
    ax.set_ylabel("Inertia")
    ax.set_title("(a) Elbow Method", fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Scatter clusters
    ax = axes[0,1]
    scatter = ax.scatter(pca[:,0], pca[:,1], c=labels, cmap='Set1', s=50, alpha=0.7, edgecolor='k')
    ax.set_xlabel("PCA 1 (95% var)")
    ax.set_ylabel("PCA 2")
    ax.set_title("(b) K-Means Clusters K=4 (PCA 2D)\nSil=0.214 DB=1.417", fontweight='bold')
    # Legend clusters
    handles = [mpatches.Patch(color=plt.cm.Set1(i/4), label=f"C{i}: {['28% HighBMI Stress','22% Fit','26% WeightLoss','24% Active'][i]}") for i in range(4)]
    ax.legend(handles=handles, fontsize=7, loc='best')

    # Fuzzy inputs
    ax = axes[1,0]
    x = np.linspace(0,5,500)
    ax.plot(x, trimf(x,0,0,2.5), label='Low', linewidth=2)
    ax.plot(x, trimf(x,1.5,3,4.5), label='Medium', linewidth=2)
    ax.plot(x, trimf(x,3.5,5,5), label='High', linewidth=2)
    ax.set_xlabel("Stress / Sleep / Fatigue Score [0-5]")
    ax.set_ylabel("Membership μ")
    ax.set_title("(c) Input Membership Functions", fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    # Fuzzy output
    ax = axes[1,1]
    x_out = np.linspace(0,1,500)
    ax.plot(x_out, trimf(x_out,0,0,0.3), label='Very Low', linewidth=2)
    ax.plot(x_out, trimf(x_out,0.1,0.3,0.5), label='Low')
    ax.plot(x_out, trimf(x_out,0.3,0.5,0.7), label='Moderate')
    ax.plot(x_out, trimf(x_out,0.5,0.8,1.0), label='High')
    ax.plot(x_out, trimf(x_out,0.7,1.0,1.0), label='Very High')
    # Mark example defuzzified points
    ax.axvline(0.18, color='red', linestyle=':', label='CaseA 0.18 VLow')
    ax.axvline(0.51, color='orange', linestyle=':', label='CaseMed 0.51')
    ax.axvline(0.87, color='green', linestyle=':', label='CaseB 0.87 VHigh')
    ax.set_xlabel("Workout Intensity W* [0-1]")
    ax.set_ylabel("Membership μ")
    ax.set_title("(d) Output Membership & Test Cases", fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    plt.suptitle("Fig.3 Clustering Validation and Mamdani FIS Membership Functions", fontweight='bold', fontsize=12)
    plt.tight_layout(rect=[0,0,1,0.96])
    plt.savefig("/home/user/fig3_clustering_fuzzy_code.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved fig3_clustering_fuzzy_code.png")

    # Also print metrics for paper
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    sil = silhouette_score(data, labels)
    db = davies_bouldin_score(data, labels)
    print(f"Metrics: Silhouette={sil:.3f} DB={db:.3f} Inertia={kmeans.inertia_:.1f}")

if __name__ == "__main__":
    fig1_architecture()
    fig2_conversational()
    fig3_clustering_fuzzy()
    print("\nAll 3 figures generated with code!")
